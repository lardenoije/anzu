"""Pipeline steps: each reads the configuration, writes its outputs and rebuilds the report.

Steps can be run one at a time from the command line or from Python. Each step writes its
summary to ``results/<step>.json``, records itself in ``run.json`` and rebuilds the report.
"""

from __future__ import annotations

import importlib.util
import time
import warnings
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from anzu.agreement import SampleData, agreement_table, label_enrichment, percentiles
from anzu.config import STRUCTURE_FLAGS, Config, IntegrationConfig, StructureSettings
from anzu.findings import Finding, worst_level
from anzu.geometry import scale_matrix
from anzu.ids import make_cell_keys
from anzu.inputs import SampleInputs, inputs_summary, inspect_inputs
from anzu.integrate import (
    CLUSTERINGS,
    IntegrationResult,
    build_protein,
    build_rna,
    clustering_stability,
    compare_clusterings,
    embed_and_cluster,
    joint_additions,
    joint_concat,
    joint_mofa,
    joint_subset,
    joint_wnn,
    merge_joint,
    store_normalized,
    wnn_weight_findings,
)
from anzu.outlines import OutlineWriter, outline_table
from anzu.outputs import (
    folder,
    has_finished,
    mark_damaged,
    mark_not_run,
    mark_unfinished,
    package_versions,
    peak_memory_gb,
    read_json,
    read_run,
    record_step,
    replacing,
    write_json,
)
from anzu.pipeline import unmet
from anzu.plots.agreement import plot_fold_enrichment, plot_percentile_bins
from anzu.plots.ids import plot_centroid_offsets, plot_coverage_map, plot_offset_vectors
from anzu.plots.integrate import (
    plot_contingency,
    plot_counts_vs_area,
    plot_markers,
    plot_spatial,
    plot_subclusters,
    plot_umaps,
    plot_weights,
)
from anzu.plots.qc import (
    plot_channel_maps,
    plot_channel_scores,
    plot_protein_filters,
    plot_rna_qc,
)
from anzu.plots.quantify import (
    plot_channel_distributions,
    plot_compartment_ratio,
    plot_dapi_correlation,
)
from anzu.plots.registration import plot_example_tiles, plot_shift_histogram, plot_shift_map
from anzu.plots.structures import (
    figure_name,
    mask_figure_name,
    plot_cell_distances_map,
    plot_density,
    plot_distance_kde,
    plot_gallery,
    plot_intensity_histograms,
    plot_object_overview,
    plot_regions,
)
from anzu.qc.channels import ChannelQcResult, check_channels
from anzu.qc.filters import FilterResult, apply_filters
from anzu.qc.ids import IdCheckResult, check_cell_ids
from anzu.qc.registration import RegistrationResult, check_registration
from anzu.quantify import QuantResult, prepare_outlines, quantify_sample
from anzu.refine import (
    choose_anchor,
    gate_by_reference,
    gate_protein,
    refine,
    rna_calls,
    spatial_check,
)
from anzu.report.builder import build_report
from anzu.sources import StructureSource, sources_for
from anzu.structure_curation import (
    CurationError,
    add_censoring,
    curation_template,
    read_curation,
    read_stained_region,
    write_for_editing,
)
from anzu.structure_distances import (
    DISTANCE_COLUMNS,
    CellDistances,
    DamagedFileError,
    cell_outlines,
    measure_distances,
    reading,
    update_mudata,
    with_distance_columns,
)
from anzu.structure_files import (
    RUN_STRUCTURES,
    StructureFileError,
    StructureFiles,
    current_file,
    output_names,
    remove_left_folders,
    temporary_folder,
)
from anzu.structure_qc import (
    GALLERY_SEED,
    DensityResult,
    GalleryItem,
    density_by_distance,
    gallery_items,
)
from anzu.structure_segmentation import (
    StructureObjects,
    outline_objects,
    segment_stain,
    write_geojson,
    write_labels,
)
from anzu.structures import (
    StructureMasks,
    build_masks,
    check_tissue,
    mask_grid,
    read_binned,
    read_on_grid,
    read_window_on_grid,
    tissue_mask,
    write_masks,
)

#: Figures of the ID check, with their report captions.
ID_FIGURES: dict[str, str] = {
    "ids_centroid_offsets": (
        "Distance between the platform's cell centroids and anzu's polygon centroids. "
        "Expected near zero; a broad or shifted distribution points to a coordinate or ID error."
    ),
    "ids_offset_vectors": (
        "Direction of the centroid offsets (dx, dy). A cloud centered on zero means no "
        "systematic shift; the orange point is the mean."
    ),
    "ids_coverage_map": (
        "Cells at their polygon centroids, with cells partly or fully outside the protein "
        "image highlighted, and the outline of each image."
    ),
}


def _not_needed(config: Config, step: str) -> list[Finding] | None:
    """Mark a step as not needed when no sample has the modalities it needs.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name.

    Returns
    -------
    list of Finding or None
        The finding that says why (the report is rebuilt to show it), or None when the step
        applies and should run.
    """
    reason = unmet(config, step)
    if reason is None:
        return None
    findings = mark_not_run(config, step, reason)
    build_report(config.output_dir, config.project)
    return findings


#: The table that shows which samples a step's results hold, and its column with the sample.
#: The proximity table has donors, or samples where a donor has several.
STEP_TABLES: dict[str, tuple[str, str]] = {
    "qc-registration": ("qc_registration.csv", "sample_id"),
    "quantify": ("protein_pixels.parquet", "sample_id"),
    "qc": ("cells_qc.parquet", "sample_id"),
    "structures": ("structure_regions.csv", "sample_id"),
    "agreement": ("agreement.csv", "sample_id"),
    "integrate": ("clusters.parquet", "sample_id"),
    "proximity": ("proximity_summary.csv", "unit"),
}


def _earlier_results(config: Config, step: str) -> set[tuple[str, ...]]:
    """Return which samples the results in the output folder hold for a step.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name, a key of :data:`STEP_TABLES`.

    Returns
    -------
    set of tuple
        ``(sample,)``, or ``(sample, structure name)`` for the structures step. Empty when
        the step has no results yet, or its table cannot be read.
    """
    file, column = STEP_TABLES[step]
    columns = [column, "structure"] if step == "structures" else [column]
    path = Path(config.output_dir) / "tables" / file
    if not path.is_file():
        return set()
    try:
        # Only these columns: the tables with one row per cell are large.
        if path.suffix == ".parquet":
            table = pd.read_parquet(path, columns=columns)
        else:
            table = pd.read_csv(path, usecols=columns, dtype=str)
    except (OSError, ValueError):
        return set()  # a damaged table: nothing to keep
    return set(table.drop_duplicates().astype(str).itertuples(index=False, name=None))


def _keep_earlier(config: Config, step: str, inputs: list[SampleInputs]) -> list[Finding] | None:
    """Stop a step before it replaces results it cannot make again now.

    A step leaves out a sample whose inputs cannot be used. When its earlier results do hold
    that sample, going on would delete them, for example because a drive is not connected.
    ``anzu run`` stops at such an input before any step; this does the same for a step that
    is run by itself. Without earlier results of the sample, the step goes on with the other
    samples.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name, a key of :data:`STEP_TABLES`.
    inputs
        Inspection results, one per sample of the configuration.

    Returns
    -------
    list of Finding or None
        One failed check per sample (or structure name) that would be lost, after which the
        step must return without changing anything (the report is rebuilt to show the
        inputs). None when the step can go on.
    """
    lost: list[tuple[str, str]] = []  # sample ID, and the structure name or ""
    pairs = list(zip(config.samples, inputs, strict=True))
    if step == "structures":
        # A structure is lost when its own image or outlines are missing, too.
        for sample, info in pairs:
            readable = {n for n, entry in info.structures.items() if entry.ok and info.usable}
            lost += [(sample.id, e.name) for e in sample.structures if e.name not in readable]
    else:
        lost = [(s.id, "") for s, i in pairs if not i.usable]
    if not lost:
        return None
    earlier = _earlier_results(config, step)
    donor_of = {s.id: s.donor_id for s in config.samples}
    if step == "structures":
        lost = [pair for pair in lost if pair in earlier]
    elif step == "proximity":
        lost = [(s, n) for s, n in lost if (s,) in earlier or (donor_of[s],) in earlier]
    else:
        lost = [(s, n) for s, n in lost if (s,) in earlier]
    if not lost:
        return None
    findings = []
    for sample_id, name in lost:
        prefix, what = (f"{name}: ", "structure") if name else ("", "sample")
        findings.append(Finding(
            "fail", step, f"{prefix}not run: an input is missing or cannot be used (see "
            "Inputs), and running without it would delete the earlier results of this "
            f"{what}. Nothing was changed. Make the input available (for example, connect the "
            f"drive) and run the step again, or remove the {what} from the configuration",
            sample_id))  # fmt: skip
    build_report(config.output_dir, config.project)
    return findings


def _left_out(sample_id: str, check: str, have: tuple[str, ...], needs: tuple[str, ...],
              what: str) -> Finding:  # fmt: skip
    """Return the finding for a sample that a combined step leaves out.

    Parameters
    ----------
    sample_id
        Sample ID.
    check
        The step's check name, for example ``"agreement"``.
    have
        The sample's modalities.
    needs
        The modalities the step needs.
    what
        What the sample is left out of, for example ``"joint clustering"``.

    Returns
    -------
    Finding
        An info finding that names the missing modality.
    """
    names = {"rna": "transcriptomics data", "protein": "protein image"}
    missing = " and no ".join(names[m] for m in needs if m not in have)
    return Finding("info", check, f"left out of {what}: the sample has no {missing}",
                   sample_id)  # fmt: skip


def run_inspect(config: Config, record: bool = True) -> list[SampleInputs]:
    """Inspect every input (metadata only) and write ``results/inputs.json``.

    Every other step inspects the inputs first; those calls pass ``record=False``, so the
    time and memory recorded for inspect in run.json are those of inspect run on its own.

    Parameters
    ----------
    config
        The configuration.
    record
        Record the step in run.json and rebuild the report.

    Returns
    -------
    list of SampleInputs
        Per-sample metadata, placement and findings.
    """
    start = time.perf_counter()
    # Every step marks itself in run.json right before it writes its results, and so
    # reads the file only then. Reading it here first makes a step run on its own stop at
    # an unreadable run.json (with the error of read_run) before its long work, not after.
    read_run(config.output_dir)
    results = inspect_inputs(config)
    write_json(folder(config.output_dir, "results") / "inputs.json", inputs_summary(results))
    findings = [f for r in results for f in r.findings]
    if record:
        record_step(config, "inspect", time.perf_counter() - start, worst_level(findings))
        build_report(config.output_dir, config.project)
    return results


#: Figures of the channel checks (per-sample channel maps are added per sample).
CHANNEL_FIGURES: dict[str, str] = {
    "qc_channel_scores": (
        "Cell signal (how far the brightest cells stand out from a typical cell, as a "
        "fraction of the data type's range) against the size of tile seams relative to that "
        "signal. Channels left of the vertical line are low-signal; channels above the "
        "horizontal line have suspected tiling. Thresholds are qc.channels settings; the "
        "low-signal threshold is lower for 16-bit than for 8-bit images."
    ),
}

#: Caption of the per-sample channel maps.
CHANNEL_MAP_CAPTION: str = (
    "Every channel at low resolution, scaled from its background to the 99.5th percentile of "
    "its tissue pixels so that dim structure, including tile patterns, becomes visible. "
    "Flags are shown under each name. The orange line on the first channel is the edge of the "
    "tissue that the checks use."
)

#: Figures of the cell filters.
FILTER_FIGURES: dict[str, str] = {
    "qc_rna": (
        "Gene counts and genes per cell, with the filter thresholds (dashed; cells removed by "
        "an RNA filter in orange), and where the removed cells are (bottom). Removed cells "
        "that gather in one region point to a problem there, such as damaged or detached "
        "tissue, rather than to single small cells."
    ),
    "qc_protein_filters": (
        "Total protein intensity per cell (top; cells removed by a protein filter in orange) "
        "and where the removed cells are (bottom). Removed cells that cluster in one region "
        "point to an artifact there rather than to single bright cells. Negative totals "
        "(possible in background-subtracted Xenium Protein channels) are drawn left of zero."
    ),
}


@dataclass
class QcResult:
    """Results of the QC step.

    Parameters
    ----------
    inputs
        Inspection results.
    ids
        Cell identity and coordinate results of the usable samples.
    channels
        Channel check results of the usable samples.
    filters
        Cell filter results of the usable samples.
    findings
        All findings of the step, including skipped samples.
    """

    inputs: list[SampleInputs]
    ids: list[IdCheckResult]
    channels: list[ChannelQcResult] = field(default_factory=list)
    filters: list[FilterResult] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


def _quantification(config: Config) -> tuple[pd.DataFrame | None, dict]:
    """Whole-cell means and per-sample summaries from an earlier ``anzu quantify`` run.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    tuple
        Whole-cell means of all samples (None if the quantification was not run) and the
        quantification summaries per sample (empty if not run).
    """
    table = folder(config.output_dir, "tables") / "protein_mean.parquet"
    if not table.is_file():
        return None, {}
    means = pd.read_parquet(table)
    means = means[means["compartment"] == "cell"]
    summaries = (read_json(folder(config.output_dir, "results") / "quantify.json") or {}).get(
        "summaries", {}
    )
    return means, summaries


def run_qc(config: Config) -> QcResult:
    """Run the quality control (QC) checks and the cell filters.

    Cell identity and coordinates; protein channels (saturation, signal, background, tile
    seams, no-data regions); RNA QC; and the RNA and protein cell filters. The channel
    signal, the tiling check and the protein filters use the output of ``anzu quantify``;
    without it they are skipped with a warning.

    Writes ``tables/cells.parquet`` and ``tables/qc_ids.csv`` (cell IDs),
    ``tables/boundaries.parquet`` (cell and nucleus outlines in µm, see
    :mod:`anzu.outlines`),
    ``tables/qc_channels.csv`` (one row per sample and channel), ``tables/cells_qc.parquet``
    (QC values and filter results per cell), ``tables/qc_filters.csv`` (cells removed per
    filter and sample), the figures, and ``results/qc_ids.json``, ``qc_channels.json`` and
    ``qc_filters.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    QcResult
        Inspection, check and filter results.
    """
    inputs = run_inspect(config, record=False)
    start = time.perf_counter()
    kept = _keep_earlier(config, "qc", inputs)
    if kept is not None:
        return QcResult(inputs, [], findings=kept)
    means, quant_summaries = _quantification(config)
    result = QcResult(inputs, [])
    id_findings: list[Finding] = []
    channel_findings: list[Finding] = []
    filter_findings: list[Finding] = []
    tables = folder(config.output_dir, "tables")
    # Cell and nucleus outlines of every sample, for the exports. Written one sample at a
    # time while the outlines are loaded anyway, so they are never all in memory together.
    outline_writer = OutlineWriter(tables / "boundaries.parquet")
    for sample, inp in zip(config.samples, inputs, strict=True):
        if not inp.usable:
            id_findings.append(
                Finding(
                    "fail", "cell_ids", "skipped: the inputs are not usable (see Inputs)", sample.id
                )
            )
            continue
        src = sources_for(sample, inp)
        data = src.cells.cells()
        outline_writer.add(outline_table(sample.id, data.cell_boundaries, data.nucleus_boundaries))
        protein = src.protein
        placement = None if protein is None else (protein.matrix, protein.shape_yx)
        ids = check_cell_ids(sample.id, data, placement, config.qc.ids)
        result.ids.append(ids)
        id_findings += ids.findings

        # Protein channel checks, for a sample with a protein image.
        sample_means = None
        filter_channels: list[str] = []
        if protein is not None:
            if means is not None:
                sample_means = means[means["sample_id"] == sample.id].set_index("cell_id")
                if sample_means.empty:
                    sample_means = None
            saturation = {
                name: v["saturated_fraction"]
                for name, v in quant_summaries.get(sample.id, {}).get("channels", {}).items()
            }
            checked = check_channels(
                sample.id,
                protein.image(),
                protein.channels,
                protein.matrix,
                src.frame.nuclear_image(),
                src.frame.pixel_size_um,
                sample_means,
                saturation or None,
                config.qc.channels,
                config.protein,
                config.quantify.saturated_warn_fraction,
                protein.config.background_regions,
                xenium_protein_channels=protein.xenium_protein_channels,
                tissue_settings=config.structures.tissue,
                cell_xy_um=ids.cells[["centroid_x_um", "centroid_y_um"]].to_numpy(float),
            )
            result.channels.append(checked)
            channel_findings += checked.findings
            filter_channels = [c for c in protein.channels if c != protein.nuclear_channel]

        # Cell filters: RNA for a sample with transcriptomics, and protein for one with a
        # protein image. A cell is kept when it passes the filters of every modality its
        # sample has.
        filtered = apply_filters(
            sample.id, None if src.rna is None else src.rna.counts(), sample_means,
            filter_channels, config.rna.filters, config.protein.filters,
            has_protein=protein is not None,
            cell_area_um2=ids.cells.set_index("cell_id")["cell_area_um2"],
        )  # fmt: skip
        result.filters.append(filtered)
        filter_findings += filtered.findings
    # From here on the results change, until record_step at the end.
    mark_unfinished(config, "qc")
    outline_writer.close()  # moves the finished table into place

    fig_dir = folder(config.output_dir, "figures")
    results_dir = folder(config.output_dir, "results")

    # Cell identity and coordinates.
    figures = []
    summaries = {r.sample_id: r.summary for r in result.ids}
    cells = None
    if result.ids:
        cells = pd.concat([r.cells for r in result.ids], ignore_index=True)
        cells.to_parquet(tables / "cells.parquet", index=False)
        pd.DataFrame(summaries).T.rename_axis("sample_id").to_csv(tables / "qc_ids.csv")
        by_id = {i.sample_id: i for i in inputs}
        # Centroid offsets need the platform's own centroids, which outlines from a file
        # do not have.
        compared = [s for s, x in summaries.items() if x["offset_median_um"] is not None]
        if compared:
            with_offsets = cells[cells["sample_id"].isin(compared)]
            plot_centroid_offsets(with_offsets, config.qc.ids.centroid_offset_warn_um, fig_dir)
            plot_offset_vectors(with_offsets, fig_dir)
        plot_coverage_map(
            cells,
            {s: by_id[s].reference.extent_um for s in summaries},
            {
                s: (by_id[s].placement.matrix, by_id[s].protein.shape[1:])
                for s in summaries
                if by_id[s].protein is not None
            },
            fig_dir,
            scale_bar=config.figures.scale_bar,
        )
        figures = [(name, caption) for name, caption in ID_FIGURES.items()
                   if compared or name == "ids_coverage_map"]  # fmt: skip
    write_json(
        results_dir / "qc_ids.json",
        {"summaries": summaries, "findings": [f.to_dict() for f in id_findings],
         "figures": figures},
    )  # fmt: skip

    # Channels.
    figures = []
    channel_extra = {}
    if not any(s.protein is not None for s in config.samples):
        channel_extra["not_run"] = "no sample has a protein image"
    if result.channels:
        pd.concat([r.table for r in result.channels], ignore_index=True).to_csv(
            tables / "qc_channels.csv", index=False
        )
        settings = config.qc.channels
        plot_channel_scores(result.channels, settings.tiling_ratio_warn, fig_dir)
        figures = list(CHANNEL_FIGURES.items())
        for r in result.channels:
            plot_channel_maps(r, fig_dir, scale_bar=config.figures.scale_bar)
            figures.append(
                (f"qc_channel_maps_{r.sample_id}", f"{r.sample_id}. {CHANNEL_MAP_CAPTION}")
            )
    write_json(
        results_dir / "qc_channels.json",
        {
            "summaries": {r.sample_id: r.summary for r in result.channels},
            "channels": {
                r.sample_id: r.table.drop(columns="sample_id").to_dict(orient="records")
                for r in result.channels
            },
            "findings": [f.to_dict() for f in channel_findings],
            "figures": figures,
            **channel_extra,
        },
    )

    # Cell filters.
    figures = []
    removed = {r.sample_id: r.summary for r in result.filters}
    if result.filters:
        pd.concat([r.cells for r in result.filters], ignore_index=True).to_parquet(
            tables / "cells_qc.parquet", index=False
        )
        rows = {
            sid: {"n_cells": s["n_cells"], **{f"removed_{k}": v for k, v in s["removed"].items()},
                  "n_kept": s["n_kept"]}
            for sid, s in removed.items()
        }  # fmt: skip
        pd.DataFrame(rows).T.rename_axis("sample_id").to_csv(tables / "qc_filters.csv")
        # Each figure shows the samples that have the modality.
        with_rna = [r for r in result.filters if "rna_counts" in r.cells]
        if with_rna:
            plot_rna_qc(with_rna, config.rna.filters.min_counts, config.rna.filters.min_genes,
                        fig_dir, centroids=cells, scale_bar=config.figures.scale_bar)  # fmt: skip
            figures.append(("qc_rna", FILTER_FIGURES["qc_rna"]))
        with_protein = [r for r in result.filters if "pass_protein_intensity" in r.cells]
        if cells is not None and with_protein:
            plot_protein_filters(with_protein, cells, fig_dir, config.figures.scale_bar)
            figures.append(("qc_protein_filters", FILTER_FIGURES["qc_protein_filters"]))
    write_json(
        results_dir / "qc_filters.json",
        {"summaries": removed, "findings": [f.to_dict() for f in filter_findings],
         "figures": figures},
    )  # fmt: skip

    result.findings = id_findings + channel_findings + filter_findings
    record_step(config, "qc", time.perf_counter() - start, worst_level(result.findings),
                {"cells_removed": removed})  # fmt: skip
    build_report(config.output_dir, config.project)
    return result


#: Figures of the registration check, with their report captions.
REGISTRATION_FIGURES: dict[str, str] = {
    "registration_shift_map": (
        "Offset of the protein image against the Xenium image per tile, as arrows over the "
        "tissue (enlarged). Arrows that all point the same way mean a constant offset; arrows "
        "that turn around the section mean leftover rotation; arrows pointing outward or "
        "inward mean a scale difference. An orange dot marks a tile where the two DAPI "
        "images do not match well enough to measure an offset."
    ),
    "registration_shift_histogram": "Offset per reliable tile.",
    "registration_example_tiles": (
        "Example tiles with both DAPI images overlaid. Check that the offset reported for "
        "each tile matches what you see."
    ),
}


@dataclass
class RegistrationRun:
    """Results of the registration step.

    Parameters
    ----------
    inputs
        Inspection results.
    results
        Registration results of the usable samples.
    findings
        All findings of the step, including skipped samples.
    """

    inputs: list[SampleInputs]
    results: list[RegistrationResult]
    findings: list[Finding] = field(default_factory=list)


def run_qc_registration(config: Config) -> RegistrationRun:
    """Check the registration of every sample (Xenium DAPI against protein DAPI).

    Writes ``tables/registration_tiles.csv`` (one row per tile), ``tables/qc_registration.csv``
    (one row per sample), the figures and ``results/qc_registration.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    RegistrationRun
        Inspection and registration results.
    """
    inputs = run_inspect(config, record=False)
    not_needed = _not_needed(config, "qc-registration")
    if not_needed is not None:
        return RegistrationRun(inputs, [], not_needed)
    kept = _keep_earlier(config, "qc-registration", inputs)
    if kept is not None:
        return RegistrationRun(inputs, [], kept)
    start = time.perf_counter()
    settings = config.qc.registration
    results: list[RegistrationResult] = []
    findings: list[Finding] = []
    images = {}
    for sample, inp in zip(config.samples, inputs, strict=True):
        if not sample.has("rna", "protein"):
            continue  # nothing to register (the inspect step says so)
        if not inp.usable:
            findings.append(
                Finding(
                    "fail",
                    "registration",
                    "skipped: the inputs are not usable (see Inputs)",
                    sample.id,
                )
            )
            continue
        src = sources_for(sample, inp)
        reference = src.frame.nuclear_image()
        protein = src.protein.image()
        channel = protein.channel_index(src.protein.nuclear_channel)
        ps = src.frame.pixel_size_um
        result = check_registration(
            sample.id, reference, ps, protein, channel, src.protein.matrix, settings
        )
        results.append(result)
        findings += result.findings
        images[sample.id] = (reference, ps, protein, channel, src.protein.matrix)

    # From here on the results change, until record_step at the end.
    mark_unfinished(config, "qc-registration")
    summaries = {}
    figures = []
    if results:
        tables = folder(config.output_dir, "tables")
        pd.concat([r.tiles for r in results], ignore_index=True).to_csv(
            tables / "registration_tiles.csv", index=False
        )
        for r in results:
            flat = {k: v for k, v in r.summary.items() if k != "affine"}
            flat.update({f"affine_{k}": v for k, v in (r.summary["affine"] or {}).items()})
            summaries[r.sample_id] = flat
        pd.DataFrame(summaries).T.rename_axis("sample_id").to_csv(tables / "qc_registration.csv")
        fig_dir = folder(config.output_dir, "figures")
        plot_shift_map(results, fig_dir, scale_bar=config.figures.scale_bar)
        plot_shift_histogram(results, settings.warn_median_um, fig_dir)
        plot_example_tiles(results, images, fig_dir, scale_bar=config.figures.scale_bar)
        figures = list(REGISTRATION_FIGURES.items())

    write_json(
        folder(config.output_dir, "results") / "qc_registration.json",
        {"summaries": summaries, "findings": [f.to_dict() for f in findings], "figures": figures},
    )
    record_step(config, "qc-registration", time.perf_counter() - start, worst_level(findings))
    build_report(config.output_dir, config.project)
    return RegistrationRun(inputs, results, findings)


#: Figures of the quantification step, with their report captions.
QUANTIFY_FIGURES: dict[str, str] = {
    "quantify_channel_distributions": (
        "Per-cell mean intensity (whole cell) per channel, on a log scale. Samples should "
        "have similar shapes; a sample shifted as a whole points to a staining or imaging "
        "difference that normalization has to handle. Negative means (possible in "
        "background-subtracted Xenium Protein channels) are drawn left of zero."
    ),
    "quantify_compartment_ratio": (
        "Median nucleus-to-cytoplasm ratio per channel. Nuclear markers (such as DAPI) sit "
        "to the right of zero; cytoplasmic and membrane markers at or left of it."
    ),
    "quantify_dapi_correlation": (
        "Correlation between the protein DAPI and the Xenium DAPI inside each cell. Cells "
        "whose two images line up score high; a low or spread-out distribution means the "
        "registration is off at the scale of single cells."
    ),
}

#: Statistics written as tables, in order.
QUANTIFY_STATS: tuple[str, ...] = ("mean", "sd", "median", "saturated")


@dataclass
class QuantifyRun:
    """Results of the quantification step.

    Parameters
    ----------
    inputs
        Inspection results.
    results
        Quantification results of the usable samples.
    findings
        All findings of the step, including skipped samples.
    """

    inputs: list[SampleInputs]
    results: list[QuantResult]
    findings: list[Finding] = field(default_factory=list)


def run_quantify(config: Config) -> QuantifyRun:
    """Measure protein intensities per cell, nucleus and cytoplasm for every sample.

    Writes ``tables/protein_<stat>.parquet`` (one row per cell and compartment, one column
    per channel) for the mean, standard deviation, saturated fraction and (if enabled)
    median; ``tables/protein_pixels.parquet`` (pixels and area per cell and compartment);
    ``tables/qc_dapi_cells.parquet`` (per-cell DAPI correlation); the figures; and
    ``results/quantify.json``. Time and peak memory go into ``run.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    QuantifyRun
        Inspection and quantification results.
    """
    inputs = run_inspect(config, record=False)
    not_needed = _not_needed(config, "quantify")
    if not_needed is not None:
        return QuantifyRun(inputs, [], not_needed)
    kept = _keep_earlier(config, "quantify", inputs)
    if kept is not None:
        return QuantifyRun(inputs, [], kept)
    start = time.perf_counter()
    settings = config.quantify
    results: list[QuantResult] = []
    findings: list[Finding] = []
    for sample, inp in zip(config.samples, inputs, strict=True):
        if sample.protein is None:
            continue  # nothing to measure (the inspect step says so)
        if not inp.usable:
            findings.append(
                Finding(
                    "fail", "quantify", "skipped: the inputs are not usable (see Inputs)", sample.id
                )
            )
            continue
        src = sources_for(sample, inp)
        protein = src.protein
        try:
            nuclei = src.cells.outlines("nucleus")
        except FileNotFoundError:
            nuclei = None
            message = "no nucleus outlines; only whole cells are measured"
            findings.append(Finding("info", "quantify", message, sample.id))
        outlines = prepare_outlines(src.cells.outlines("cell"), nuclei, protein.matrix)
        result = quantify_sample(
            sample.id,
            outlines,
            protein.image(),
            protein.channels,
            protein.nuclear_channel,
            protein.matrix,
            settings,
            # The DAPI correlation compares two images; when the protein image is itself the
            # frame there is only one.
            reference=None if src.frame.source == "protein" else src.frame.nuclear_image(),
            reference_pixel_um=src.frame.pixel_size_um,
            xenium_protein_channels=protein.xenium_protein_channels,
        )
        results.append(result)
        findings += result.findings

    # From here on the results change, until record_step at the end. Not marked earlier: a
    # stop during the measurements, which take most of the time, changes nothing.
    mark_unfinished(config, "quantify")
    summaries = {r.sample_id: r.summary for r in results}
    figures = []
    if results:
        tables = folder(config.output_dir, "tables")
        for stat in QUANTIFY_STATS:
            if stat in results[0].stats:
                frame = pd.concat([r.table(stat) for r in results], ignore_index=True)
                frame.to_parquet(tables / f"protein_{stat}.parquet", index=False)
        pd.concat([r.pixel_table() for r in results], ignore_index=True).to_parquet(
            tables / "protein_pixels.parquet", index=False
        )
        dapi = [
            pd.DataFrame(
                {
                    "cell_key": make_cell_keys(r.sample_id, r.cell_ids),
                    "sample_id": r.sample_id,
                    "cell_id": r.cell_ids,
                    "dapi_r": r.dapi_r,
                    "n_pixels": r.counts[0],
                }
            )
            for r in results
        ]
        pd.concat(dapi, ignore_index=True).to_parquet(tables / "qc_dapi_cells.parquet", index=False)
        fig_dir = folder(config.output_dir, "figures")
        plot_channel_distributions(results, fig_dir)
        plot_compartment_ratio(results, fig_dir)
        figures = list(QUANTIFY_FIGURES.items())
        compared = [r for r in results if r.summary["dapi_r_median"] is not None]
        if compared:
            plot_dapi_correlation(compared, settings.dapi_correlation_warn, fig_dir)
        else:
            figures = [f for f in figures if f[0] != "quantify_dapi_correlation"]

    seconds = time.perf_counter() - start
    memory = peak_memory_gb()
    write_json(
        folder(config.output_dir, "results") / "quantify.json",
        {
            "summaries": summaries,
            "seconds": round(seconds, 1),
            "memory": memory,
            "findings": [f.to_dict() for f in findings],
            "figures": figures,
        },
    )
    record_step(config, "quantify", seconds, worst_level(findings), {"peak_memory": memory})
    build_report(config.output_dir, config.project)
    return QuantifyRun(inputs, results, findings)


#: Caption of the region map of each structure name.
STRUCTURE_REGION_CAPTION: str = (
    "Tissue (from the reference DAPI), colored by where the structure's stain was acquired. "
    "Structures can only be found in the stained region. Unstained tissue censors the "
    "distances of nearby cells, because a structure hidden there could be closer; thin or "
    "small pieces along the tissue edge are left out of the censoring."
)


@dataclass
class StructuresRun:
    """Results of the structures step.

    Parameters
    ----------
    inputs
        Inspection results.
    masks
        Masks of every sample and structure name that could be processed.
    registration
        Registration checks of separate structure images, by (sample ID, structure name).
    findings
        All findings of the step.
    objects
        Segmented (or ready-made) structures of every sample and structure name.
    distances
        Distances from the cells to the structures, per sample and structure name.
    """

    inputs: list[SampleInputs]
    masks: list[StructureMasks]
    registration: dict[tuple[str, str], RegistrationResult] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    objects: list[StructureObjects] = field(default_factory=list)
    distances: list[CellDistances] = field(default_factory=list)


def _region_findings(
    masks: StructureMasks, source: StructureSource, warn_fraction: float, max_level: float
) -> list[Finding]:
    """Return the findings about the masks of one sample and structure name.

    Parameters
    ----------
    masks
        The masks and their summary.
    source
        The structure source (for its kind).
    warn_fraction
        Warn when unstained tissue is more than this fraction of the tissue.
    max_level
        ``unstained_max_level`` (quoted in the messages).

    Returns
    -------
    list of Finding
        Findings with the check ``"structures"``.
    """
    x, name, sample = masks.summary, masks.name, masks.sample_id

    def finding(level: str, message: str) -> Finding:
        return Finding(level, "structures", f"{name}: {message}", sample)

    areas = f"tissue {x['tissue_mm2']:.2f} mm², stained region {x['stained_mm2']:.2f} mm²"
    if x.get("stained_from_file"):
        unstained = x["unstained_mm2"]
        return [
            finding(
                "info",
                f"{areas}; the stained region comes from the stained_region file, and the "
                f"{unstained:.2f} mm² of tissue outside it count as unstained "
                f"({x['censor_mm2']:.2f} mm² of it censors distances)",
            )
        ]
    if not source.has_stain:
        return [
            finding(
                "info",
                f"{areas}; ready-made outlines, so all tissue counts as stained "
                "(there is no stain to tell where it was acquired)",
            )
        ]
    if x["stained_mm2"] == 0:
        return [finding("warn", f"{areas}: no stained region found; check the channel")]
    # Where the dim side of the tissue lies between the background off the tissue (0) and
    # the bright side (1); below max_level it counts as not acquired.
    position = (
        ""
        if x["dim_level"] is None
        else (
            f"the dimmer tissue lies {x['dim_level']:.0%} of the way from the background off "
            f"the tissue ({x['background']:.4g}) to the brighter tissue ({x['bright']:.4g}); "
            f"below {max_level:.0%} it counts as not acquired"
        )
    )
    if not x["stain_split"] and x["bright_fraction"] is not None:
        # The dim side looks like the slide, but the bright side is too small to be the
        # stained region (min_stained_fraction).
        return [
            finding(
                "warn",
                f"{areas}; all tissue counts as stained: {x['bright_fraction']:.1%} of it is "
                "much brighter than the rest, too small a part to be the only tissue where "
                "the stain was acquired. If it is, give stained_region, or lower "
                f"min_stained_fraction ({position})",
            )
        ]
    if not x["stain_split"]:
        detail = f" ({position})" if position else ""
        return [finding("pass", f"{areas}; the stain covers all tissue{detail}")]
    fraction = x["unstained_fraction"]
    level = "warn" if fraction > warn_fraction else "pass"
    return [
        finding(
            level,
            f"{areas}; {fraction:.1%} of the tissue ({x['unstained_mm2']:.2f} mm²) "
            f"is unstained (warn above {warn_fraction:.0%}), of which "
            f"{x['censor_mm2']:.2f} mm² censors distances ({position})",
        )
    ]


#: Columns of ``tables/structure_regions.csv``, in order.
STRUCTURE_REGION_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "structure",
    "source",
    "mask_pixel_um",
    "tissue_mm2",
    "stained_mm2",
    "unstained_mm2",
    "unstained_fraction",
    "censor_mm2",
    "censoring_structures_mm2",
    "stained_from_file",
    "stain_split",
    "bright_fraction",
    "background",
    "dim",
    "bright",
    "dim_level",
    "edge_threshold",
    "registration_median_shift_um",
    "registration_p90_shift_um",
    "seg_pixel_um",
    "threshold_rule",
    "threshold",
    "n_objects",
    "n_kept",
    "n_censoring",
    "n_curated",
    "segmentation",
    "kept_mm2",
    "kept_fraction_of_stained",
    "n_vessel_like",
    "n_below_min_area",
    "n_tissue_edge",
    "n_too_large",
    "n_elongated",
    "n_outside_tissue",
    "polygon_pixel_area_median",
    "n_cells",
    "n_cells_in_stained_region",
    "n_cells_censored",
    "n_cells_touching",
    "median_dist_um",
    "raster_check_n",
    "raster_check_p99_um",
    "raster_centroid_check_p99_um",
)


def _distance_findings(distances: CellDistances) -> list[Finding]:
    """Return the findings about the cell distances of one sample and structure name.

    Parameters
    ----------
    distances
        The cell distances.

    Returns
    -------
    list of Finding
        Findings with the check ``"structures"``.
    """
    x, name, sample = distances.summary, distances.name, distances.sample_id

    def finding(level: str, message: str) -> Finding:
        return Finding(level, "structures", f"{name}: {message}", sample)

    out = []
    if x["n_cells_in_stained_region"] == 0:
        out.append(finding("warn", "no cell centroid lies in the stained region"))
        return out
    median = x["median_dist_um"]
    median = "" if median is None else f", median distance {median:.1f} µm"
    out.append(
        finding(
            "pass",
            f"distances for {x['n_cells_in_stained_region']:,} cells in the stained region: "
            f"{x['n_cells_touching']:,} touch a structure, {x['n_cells_censored']:,} censored"
            + median,
        )
    )
    p99 = x["raster_check_p99_um"]
    if p99 is not None:
        # The raster route (distance map of the label image) is an independent check of
        # the polygon distances: they should agree to within about a pixel.
        level = "warn" if p99 > x["raster_check_limit_um"] else "pass"
        out.append(
            finding(
                level,
                f"raster check: 99th percentile of the difference from the polygon distances "
                f"{p99:.2f} µm over {x['raster_check_n']:,} cells within "
                f"{x['distance_check_um']:g} µm (limit {x['raster_check_limit_um']:.2f} µm)",
            )
        )
    return out


def _density_findings(density: DensityResult, first_edge_um: float) -> list[Finding]:
    """Warn when the distance bands start above 0, so that cells are left out of the density.

    Parameters
    ----------
    density
        The cell density by distance of one sample and structure name.
    first_edge_um
        The first edge of ``density_bands_um`` in µm.

    Returns
    -------
    list of Finding
        One warning with the check ``"structures"``, or none when the bands start at 0.
    """
    if first_edge_um == 0:
        return []
    sample, name = (str(density.bands[c].iloc[0]) for c in ("sample_id", "structure"))
    return [
        Finding(
            "warn",
            "structures",
            f"{name}: the distance bands start at {first_edge_um:g} µm (density_bands_um): "
            f"{density.n_cells_below_first_edge:,} of {density.n_cells:,} cells, those at a "
            f"distance above 0 and below {first_edge_um:g} µm, are left out of the bands and of "
            "the overall density, and so is the tissue there",
            sample,
        )
    ]


def _object_findings(objects: StructureObjects, settings: StructureSettings) -> list[Finding]:
    """Return the findings about the structures of one sample and structure name.

    Parameters
    ----------
    objects
        The segmented or ready-made structures.
    settings
        The structure name's settings: the flags' actions, and the number of kept structures
        below which to warn (``warn_min_structures``).

    Returns
    -------
    list of Finding
        Findings with the check ``"structures"``.
    """
    x, name, sample = objects.summary, objects.name, objects.sample_id
    warn_min = settings.warn_min_structures

    def finding(level: str, message: str) -> Finding:
        return Finding(level, "structures", f"{name}: {message}", sample)

    out = []
    if x["threshold_rule"] is None and objects.thresholds.empty and x["n_objects"] == 0:
        out.append(finding("warn", "no structures: nothing above the background to segment"))
        return out
    if x["threshold_rule"] is not None:
        # Each flag with its action, since a flagged object may well be kept.
        flagged = ", ".join(
            f"{x[f'n_{r}']} {r.replace('_', ' ')} ({settings.flag_actions[r]})"
            for r in STRUCTURE_FLAGS
            if x[f"n_{r}"]
        )
        out.append(
            finding(
                "warn" if x["n_kept"] == 0 else "pass",
                f"{x['n_kept']} kept of {x['n_objects']} objects above the {x['threshold_rule']} "
                f"threshold ({x['threshold']:.4g})" + (f"; flagged: {flagged}" if flagged else ""),
            )
        )
        if 0 < x["n_kept"] < warn_min:
            out.append(
                finding(
                    "warn",
                    f"only {x['n_kept']} structures kept (warn below {warn_min}): distances "
                    "and densities rest on few structures; check the galleries",
                )
            )
        # The count should not hinge on the exact threshold.
        sens = objects.sensitivity.set_index("rule")["n_kept"]
        low = sens.get(f"{x['threshold_rule']} x0.75")
        high = sens.get(f"{x['threshold_rule']} x1.5")
        if low is not None and high is not None and max(low, high) > 2 * max(min(low, high), 1):
            out.append(
                finding(
                    "warn",
                    f"the number of structures changes more than twofold between 0.75 and 1.5 "
                    f"times the threshold ({low} and {high}); see the sensitivity table",
                )
            )
    else:
        out.append(finding("info", f"ready-made outlines: {x['n_kept']}"))
    out += _role_findings(objects)
    if x["n_outside_tissue"]:
        out.append(
            finding(
                "warn",
                f"{x['n_outside_tissue']} outlines lie partly outside the tissue (see "
                "tissue_fraction in tables/structures.parquet)",
            )
        )
    return out


def _settings_row(name: str, settings: StructureSettings) -> dict:
    """Describe the filters, flag actions and note of one structure name, for the report.

    The default actions only leave out what is likely an artifact in any stain; a stain that
    labels more than the structure of interest needs other ones, so the report states the
    ones used next to the results.

    Parameters
    ----------
    name
        Structure name.
    settings
        Its settings.

    Returns
    -------
    dict
        ``structure``, ``filters`` (text), ``actions`` (text) and ``note`` (or None).
    """
    filters = (
        f"below_min_area under {settings.min_area_um2:g} µm², too_large over "
        f"{settings.max_area_um2:g} µm², elongated above an axis ratio of "
        f"{settings.max_axis_ratio:g}, tissue_edge within {settings.edge_margin_um:g} µm of "
        f"the tissue edge, vessel_like with holes over {settings.vessel_hole_fraction:.0%} "
        "of the filled area"
    )
    actions = ", ".join(f"{flag} {action}" for flag, action in settings.flag_actions.items())
    return {"structure": name, "filters": filters, "actions": actions, "note": settings.note}


def _role_findings(objects: StructureObjects) -> list[Finding]:
    """Say which objects censor distances, and what the curation file changed.

    Parameters
    ----------
    objects
        The structures of one sample and name, with roles.

    Returns
    -------
    list of Finding
        An info finding on censoring objects (when there are any) and one on the curation.
    """
    t, x = objects.table, objects.summary
    out = []

    def finding(message: str) -> Finding:
        return Finding("info", "structures", f"{objects.name}: {message}", objects.sample_id)

    censoring = t[t["role"] == "censoring"]
    if len(censoring):
        why = censoring["decision"].str.replace("_", " ").value_counts()
        reasons = ", ".join(f"{n} {d}" for d, n in why.items())
        out.append(
            finding(
                f"{len(censoring)} objects censor distances ({reasons}): they are not "
                "structures, but cells closer to one of them than to the nearest structure "
                "are censored, since a structure may lie there"
            )
        )
    if x.get("n_curated"):
        actions = t.loc[t["curated"] != "", "curated"].value_counts()
        out.append(
            finding(
                f"curation file applied to {x['n_curated']} objects ("
                + ", ".join(f"{n} {a}" for a, n in actions.items())
                + f"), segmentation {x['segmentation']}"
            )
        )
    return out


def run_structures(config: Config) -> StructuresRun:
    """Find the tissue, and per structure name the stained region and unstained tissue.

    In three stages: masks, segmentation within the stained region, then
    each cell's distance to the nearest structure.
    Writes ``structures/masks/<sample>_<name>.ome.tif`` (the masks),
    ``structures/masks/<sample>_<name>_labels.ome.tif`` (the kept structures as labels on
    the segmentation grid), ``structures/<name>.geojson`` (their outlines in µm),
    ``tables/structure_regions.csv`` (one row per sample and structure name),
    ``tables/structures.parquet`` (every object, kept or removed),
    ``tables/structure_thresholds.csv`` and ``tables/structure_sensitivity.csv``,
    ``tables/structure_registration_tiles.csv`` (when a structure image has a nuclear
    channel), ``tables/structure_distances.parquet``, the region maps and
    ``results/structures.json``. When ``anzu.h5mu`` exists, its distance columns are
    replaced. The files in ``structures/`` and the figures are recorded in
    ``structures/written_files.json``; files there that the step did not write, or that were
    edited since, are kept (:mod:`anzu.structure_files`).

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    StructuresRun
        Inspection results, masks, registration checks and findings.
    """
    inputs = run_inspect(config, record=False)
    not_needed = _not_needed(config, "structures")
    if not_needed is not None:
        return StructuresRun(inputs, [], {}, not_needed)
    kept = _keep_earlier(config, "structures", inputs)
    if kept is not None:
        return StructuresRun(inputs, [], {}, kept)
    start = time.perf_counter()
    findings: list[Finding] = []
    all_masks: list[StructureMasks] = []
    registrations: dict[tuple[str, str], RegistrationResult] = {}
    rows: list[dict] = []
    dapi: dict[str, np.ndarray] = {}
    all_objects: list[StructureObjects] = []
    all_distances: list[CellDistances] = []
    # Stage 4: what the report's figures need, per structure name.
    densities: list[DensityResult] = []
    map_panels: dict[str, list] = {}
    mask_pixel_um: dict[str, float] = {}
    gallery_figures: dict[str, list[str]] = {}
    structures_dir = folder(config.output_dir, "structures")
    # This step rewrites every structure file and figure. Remove those of an earlier run, so
    # names, samples or figures no longer made leave nothing behind, but only files the step
    # wrote itself: files the user edited, added or configured as input stay.
    files = StructureFiles(config)
    findings += remove_left_folders(config.output_dir, "structures")
    # From here on the results change, until record_step at the end.
    mark_unfinished(config, "structures")
    files.start()
    for sample, inp in zip(config.samples, inputs, strict=True):
        if not sample.structures:
            continue
        if not inp.usable:
            findings.append(
                Finding(
                    "fail",
                    "structures",
                    "skipped: the inputs are not usable (see Inputs)",
                    sample.id,
                )
            )
            continue
        src = sources_for(sample, inp)
        frame = src.frame
        # One grid and one tissue mask per sample, shared by its structure names.
        grid = mask_grid(frame.pixel_size_um, frame.image_shape, config.structures.tissue.pixel_um)
        dapi[sample.id] = read_binned(frame.nuclear_image(), 0, grid.factor, grid.shape)
        tissue = tissue_mask(dapi[sample.id], grid.pixel_um, config.structures.tissue)
        mask_pixel_um[sample.id] = grid.pixel_um
        # Cell outlines for the distances (stage 3), read once per sample. Every cell with
        # an outline is measured, also cells the QC filters remove, so this step does not
        # depend on the QC.
        cells = cell_outlines(sample.id, src.cells.outlines("cell"))
        if not tissue.any():
            findings.append(
                Finding(
                    "fail", "structures", "no tissue found in the reference DAPI image", sample.id
                )
            )
            continue
        level, message, _ = check_tissue(
            dapi[sample.id], tissue, grid.pixel_um, cells.centroids, config.structures.tissue
        )
        if message:
            findings.append(Finding(level, "tissue", message, sample.id))
        for entry in sample.structures:
            source = src.structures.get(entry.name)
            if source is None:
                findings.append(
                    Finding(
                        "fail",
                        "structures",
                        f"{entry.name}: left out: the input cannot be used (see Inputs)",
                        sample.id,
                    )
                )
                continue
            settings = config.structures.for_name(entry.name)
            stain = None
            if source.has_stain:
                image = source.image()
                channel = image.channel_index(entry.channel)
                stain = read_on_grid(image, channel, source.matrix, grid, frame.pixel_size_um)
            given = None
            if entry.stained_region is not None:
                # A stained region drawn or edited by hand replaces the one anzu finds.
                given = read_stained_region(Path(entry.stained_region), grid,
                                            entry.polygon_units, frame.pixel_size_um)  # fmt: skip
            masks = build_masks(sample.id, entry.name, grid, tissue, stain, settings, given)
            curation = None
            if entry.curation is not None:
                try:
                    curation = read_curation(Path(entry.curation), sample.id, entry.name)
                except CurationError as err:
                    findings.append(Finding("fail", "structures", f"{entry.name}: {err}",
                                            sample.id))  # fmt: skip
                    continue
            # Stage 2: structures within the stained region, on a finer grid. Float images of
            # a whole section are kept in temporary files next to the outputs.
            seg_grid = mask_grid(frame.pixel_size_um, frame.image_shape, settings.seg_um)
            with temporary_folder(structures_dir) as work:
                try:
                    if source.segments:
                        coarse = mask_grid(frame.pixel_size_um, frame.image_shape,
                                           settings.background_pixel_um)  # fmt: skip
                        coarse_stain = read_on_grid(image, channel, source.matrix, coarse,
                                                    frame.pixel_size_um)  # fmt: skip
                        # Reads (y0, y1, x0, x1) windows of the segmentation grid.
                        read_window = partial(read_window_on_grid, image, channel,
                                              source.matrix, seg_grid,
                                              frame.pixel_size_um)  # fmt: skip
                        objects = segment_stain(sample.id, entry.name, read_window, seg_grid,
                                                coarse_stain, coarse, masks, settings,
                                                work, curation=curation,
                                                cell_xy=cells.centroids)  # fmt: skip
                    else:
                        path = entry.polygons if source.source == "polygons" else entry.mask
                        objects = outline_objects(sample.id, entry.name, source.source,
                                                  Path(path), seg_grid, masks, settings,
                                                  work, units=entry.polygon_units,
                                                  curation=curation,
                                                  cell_xy=cells.centroids)  # fmt: skip
                except CurationError as err:
                    findings.append(Finding("fail", "structures", f"{entry.name}: {err}",
                                            sample.id))  # fmt: skip
                    continue
                # Censoring structures censor like unstained tissue: add them to the
                # censoring mask before the distances and the density use it.
                add_censoring(masks, objects)
                names = output_names(entry.name, sample.id)
                with files.writing(names["masks"]) as path:
                    write_masks(path, masks)
                # Stage 3: every cell's distance to the nearest kept structure.
                distances = measure_distances(cells, objects, masks, settings, work)
                # Stage 4: cell density by distance (needs the label image's distance map).
                density = density_by_distance(objects, masks, distances.table, settings,
                                              work)  # fmt: skip
            if density is not None:
                densities.append(density)
            # Stage 4: full-resolution galleries (level 0 of the structure channel, or of the
            # reference DAPI for ready-made outlines) and the cell map's data.
            items = gallery_items(objects, GALLERY_SEED)
            if items:
                if source.has_stain:
                    crop_image, crop_channel, crop_matrix = image, channel, source.matrix
                    label = str(entry.channel)
                else:
                    crop_image, crop_channel = frame.nuclear_image(), 0
                    crop_matrix, label = scale_matrix(frame.pixel_size_um), "reference DAPI"
                crops = [_gallery_crop(crop_image, crop_channel, crop_matrix, frame, item)
                         for item in items]  # fmt: skip
                with files.drawing() as fig_dir:
                    plot_gallery(items, crops, fig_dir, entry.name, sample.id, label,
                                 scale_bar=config.figures.scale_bar,
                                 tissue=(masks.tissue, masks.grid.pixel_um))  # fmt: skip
                gallery_figures.setdefault(entry.name, []).append(sample.id)
            centroids = pd.DataFrame({"cell_key": distances.table["cell_key"],
                                      "centroid_x_um": cells.centroids[:, 0],
                                      "centroid_y_um": cells.centroids[:, 1]})  # fmt: skip
            frame_um = (frame.image_shape[1] * frame.pixel_size_um,
                        frame.image_shape[0] * frame.pixel_size_um)  # fmt: skip
            map_panels.setdefault(entry.name, []).append(
                (sample.id, distances.table.merge(centroids, on="cell_key"),
                 list(objects.outlines.values()), list(objects.censoring_outlines.values()),
                 frame_um)
            )  # fmt: skip
            with files.writing(names["labels"]) as path:
                write_labels(path, objects.labels, seg_grid.pixel_um)
            # Files for curation: a template of every object with its role, and the
            # structures and stained region for editing in a viewer such as QuPath
            # (reference image pixels).
            with files.writing(names["curation"]) as path:
                curation_template(objects.table, objects.segmentation).to_csv(path, index=False)
            ids = dict(zip(objects.table["label"].astype(int), objects.table["structure_id"],
                           strict=True))  # fmt: skip
            with files.writing(names["editing"]) as path:
                write_for_editing(path, entry.name, objects.outlines,
                                  objects.censoring_outlines, ids, masks.stained,
                                  masks.grid.pixel_um, frame.pixel_size_um)  # fmt: skip
            all_objects.append(objects)
            all_distances.append(distances)
            findings += _region_findings(
                masks, source, settings.warn_unstained_fraction, settings.unstained_max_level
            )
            row = {
                "sample_id": sample.id,
                "structure": entry.name,
                "source": source.source,
                **masks.summary,
                "registration_median_shift_um": None,
                "registration_p90_shift_um": None,
                **{k: v for k, v in objects.summary.items() if k in STRUCTURE_REGION_COLUMNS},
                **{k: v for k, v in distances.summary.items() if k in STRUCTURE_REGION_COLUMNS},
            }
            findings += _object_findings(objects, settings)
            findings += _distance_findings(distances)
            if density is not None:
                findings += _density_findings(density, settings.density_bands_um[0])
            if source.nuclear_channel is not None:
                # A separate structure image with its own nuclear stain: check its
                # registration as for the protein image (the same thresholds).
                image = source.image()
                result = check_registration(
                    sample.id,
                    frame.nuclear_image(),
                    frame.pixel_size_um,
                    image,
                    image.channel_index(source.nuclear_channel),
                    source.matrix,
                    config.qc.registration,
                )
                registrations[(sample.id, entry.name)] = result
                row["registration_median_shift_um"] = result.summary["median_shift_um"]
                row["registration_p90_shift_um"] = result.summary["p90_shift_um"]
                findings += [
                    Finding(
                        f.level, "structures", f"{entry.name}: registration: {f.message}", sample.id
                    )
                    for f in result.findings
                ]
            rows.append(row)
            all_masks.append(masks)

    tables = folder(config.output_dir, "tables")
    pd.DataFrame(rows, columns=list(STRUCTURE_REGION_COLUMNS)).to_csv(
        tables / "structure_regions.csv", index=False
    )
    _write_object_tables(all_objects, tables, files)
    _write_distances(all_distances, tables)
    # anzu.h5mu from an earlier integrate run: replace its distance columns, so the
    # clustering need not run again when only the structures changed.
    try:
        if update_mudata(Path(config.output_dir) / "anzu.h5mu",
                         pd.read_parquet(tables / "structure_distances.parquet")):  # fmt: skip
            findings.append(Finding("info", "structures", "replaced the distance columns of "
                                    "anzu.h5mu; exports made before this need a rerun (anzu run "
                                    "does this)"))  # fmt: skip
    except DamagedFileError as err:
        # integrate writes the file again, with the distances. The plan of anzu run may not
        # see the damage (inside a column), so integrate is marked for the next run.
        mark_damaged(config, "integrate")
        findings.append(Finding("warn", "structures", f"{err}; anzu integrate makes it "
                                "again, with the distances (anzu run does this, at the latest "
                                "the next time)"))  # fmt: skip
    if registrations:
        tiles = []
        for (_, name), result in registrations.items():
            t = result.tiles.copy()
            t.insert(1, "structure", name)
            tiles.append(t)
        pd.concat(tiles, ignore_index=True).to_csv(
            tables / "structure_registration_tiles.csv", index=False
        )
    _write_density_tables(densities, tables)
    figures = []
    for name in dict.fromkeys(m.name for m in all_masks):
        with files.drawing() as fig_dir:
            plot_regions(
                [m for m in all_masks if m.name == name],
                dapi,
                fig_dir,
                scale_bar=config.figures.scale_bar,
            )
            figures.append((mask_figure_name(name), STRUCTURE_REGION_CAPTION))
            figures += _stage4_figures(name, config, all_objects, all_distances, densities,
                                       map_panels.get(name, []), gallery_figures.get(name, []),
                                       dapi, mask_pixel_um, fig_dir)  # fmt: skip
    # The report shows the figures under the names they were saved with.
    figures = [(files.figure_names.get(figure, figure), caption) for figure, caption in figures]
    findings += files.finish()
    sensitivity = [o.sensitivity for o in all_objects if not o.sensitivity.empty]
    settings_rows = [_settings_row(name, config.structures.for_name(name))
                     for name in dict.fromkeys(m.name for m in all_masks)]  # fmt: skip
    write_json(
        folder(config.output_dir, "results") / "structures.json",
        {"rows": rows, "findings": [f.to_dict() for f in findings], "figures": figures,
         "sensitivity": (pd.concat(sensitivity).to_dict("records") if sensitivity else []),
         "settings": settings_rows},
    )  # fmt: skip
    record_step(config, "structures", time.perf_counter() - start, worst_level(findings))
    build_report(config.output_dir, config.project)
    return StructuresRun(inputs, all_masks, registrations, findings, all_objects,
                         all_distances)  # fmt: skip


def _write_object_tables(
    objects: list[StructureObjects], tables: Path, files: StructureFiles
) -> None:
    """Write the outlines and object tables of the structures step.

    ``structures/<name>.geojson`` per structure name (kept outlines, all samples),
    ``tables/structures.parquet`` (every object), ``tables/structure_thresholds.csv`` and
    ``tables/structure_sensitivity.csv``. Tables are written also when empty, so a rerun
    without structures replaces those of an earlier run.

    Parameters
    ----------
    objects
        Structures of every sample and structure name.
    tables
        The tables folder.
    files
        The step's output files, which keeps files of the user from being replaced.
    """
    for name in dict.fromkeys(o.name for o in objects):
        with files.writing(f"structures/{name}.geojson") as path:
            write_geojson(path, [o for o in objects if o.name == name])
    parts = [o.table for o in objects if len(o.table)]
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["structure_id", "sample_id", "structure", "label", "decision", "kept"]
    )  # fmt: skip
    for column in ("vessel_like", "kept"):
        if column in table:
            table[column] = table[column].astype("boolean")
    table.to_parquet(tables / "structures.parquet", index=False)
    thresholds = [o.thresholds for o in objects if not o.thresholds.empty]
    sensitivity = [o.sensitivity for o in objects if not o.sensitivity.empty]
    (pd.concat(thresholds, ignore_index=True) if thresholds else pd.DataFrame(
        columns=["sample_id", "structure", "rule", "threshold", "used", "stained_fraction_above"]
    )).to_csv(tables / "structure_thresholds.csv", index=False)  # fmt: skip
    (pd.concat(sensitivity, ignore_index=True) if sensitivity else pd.DataFrame(
        columns=["sample_id", "structure", "rule", "threshold", "n_objects", "n_kept", "kept_mm2"]
    )).to_csv(tables / "structure_sensitivity.csv", index=False)  # fmt: skip
    histograms = [o.histogram for o in objects if not o.histogram.empty]
    (pd.concat(histograms, ignore_index=True) if histograms else pd.DataFrame(
        columns=["sample_id", "structure", "bin_start", "bin_end", "count"]
    )).to_csv(tables / "structure_intensity_histogram.csv", index=False)  # fmt: skip


def _gallery_crop(
    image: object, channel: int, matrix: np.ndarray, frame: object, item: GalleryItem
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Read one gallery crop at the reference pixel size (level 0), through the placement.

    Parameters
    ----------
    image
        The image to crop (the structure image, or the reference DAPI).
    channel
        Channel index.
    matrix
        Affine matrix from the image's pixels to µm of the reference frame.
    frame
        The sample's reference frame (pixel size and image shape).
    item
        The gallery item (its window in µm).

    Returns
    -------
    tuple
        The crop (2-D float array) and its extent (x0, x1, y1, y0) in µm for ``imshow``.
    """
    ref_px = frame.pixel_size_um
    h, w = frame.image_shape
    ref_grid = mask_grid(ref_px, frame.image_shape, ref_px)  # whole reference pixels
    x0, y0, x1, y1 = item.window_um
    c0, c1 = max(0, int(np.floor(x0 / ref_px))), min(w, int(np.ceil(x1 / ref_px)))
    r0, r1 = max(0, int(np.floor(y0 / ref_px))), min(h, int(np.ceil(y1 / ref_px)))
    crop = read_window_on_grid(image, channel, matrix, ref_grid, ref_px, r0, r1, c0, c1)
    return crop, (c0 * ref_px, c1 * ref_px, r1 * ref_px, r0 * ref_px)


#: Captions of the stage 4 structure figures (``{name}`` is the structure name).
STRUCTURE_CAPTIONS: dict[str, str] = {
    "intensity": (
        "Background-corrected intensity of the stained tissue (all pixels, the bins the "
        "triangle rule uses; counts on a log scale), with every candidate threshold. The one "
        'used is labeled "(used)". tables/structure_intensity_histogram.csv has the counts.'
    ),
    "objects": (
        "Kept {name} (filled, with a dot so small ones show), censoring objects (outlines) "
        "and removed objects (small dots at their centroid); censoring and removed objects "
        "are colored by their first reason. Every object, with its role, is in "
        "tables/structures.parquet."
    ),
    "gallery": (
        "{sample}: {name} at full resolution, with the outline found (orange) and the tissue "
        "edge (dashed blue) where it crosses a crop. Rows: the largest kept, kept ones chosen "
        "at random, vessel-like ones, and the largest flagged for each reason (each object "
        'once); "censors" marks objects that censor distances rather than being removed. '
        "The contrast is shared within a row."
    ),
    "cell_distance": (
        "Cells at their centroids, colored by the distance from their outline to the nearest "
        "{name} outline (dark: touching; capped at 200 µm). Gray: cells outside the stained "
        "region or censored. {name} outlines in orange, censoring objects in gray."
    ),
    "distance_kde": (
        "Kernel density estimates of the distances to the nearest {name}, for cells in the "
        "stained region that are not censored, one line per sample. Cells at 0 (touching, "
        "or centroid inside) are given as a share in the legend; each curve covers the rest."
    ),
    "density": (
        "Cells per mm² of stained tissue by distance to the nearest {name} (centroid to "
        "outline). Line: the ratio of kernel density estimates of the cells and of the tissue "
        "area; points: distance bands with Poisson standard errors; diamond: inside {name}. "
        "Tissue closer to unstained tissue or a censoring object than to any {name}, and "
        "censored cells, are left out. tables/structure_density.csv has the bands. {ends}"
    ),
}


def _stage4_figures(name: str, config: Config, objects: list[StructureObjects],
                    distances: list[CellDistances], densities: list[DensityResult],
                    map_panels: list, gallery_samples: list[str], dapi: dict,
                    mask_pixel_um: dict, fig_dir: Path) -> list[tuple[str, str]]:  # fmt: skip
    """Draw the stage 4 figures of one structure name and return them with their captions.

    Parameters
    ----------
    name
        Structure name.
    config
        The configuration.
    objects, distances, densities
        Results of every sample and name (filtered to ``name`` here).
    map_panels
        Cell map panels of this name.
    gallery_samples
        Samples whose gallery of this name was drawn.
    dapi, mask_pixel_um
        Binned reference DAPI and its pixel size per sample.
    fig_dir
        Figure folder.

    Returns
    -------
    list of tuple
        (figure name, caption) in report order.
    """
    settings = config.structures.for_name(name)
    scale_bar = config.figures.scale_bar
    out = []
    mine = [o for o in objects if o.name == name]
    stained = [o for o in mine if not o.histogram.empty]
    if stained:
        plot_intensity_histograms([o.histogram for o in stained],
                                  [o.thresholds for o in stained], fig_dir)  # fmt: skip
        out.append((figure_name(name, "intensity"), STRUCTURE_CAPTIONS["intensity"]))
    if mine:
        plot_object_overview(mine, dapi, mask_pixel_um, fig_dir, scale_bar=scale_bar)
        out.append((figure_name(name, "objects"), STRUCTURE_CAPTIONS["objects"].format(name=name)))
    for sample_id in gallery_samples:
        out.append((figure_name(name, "gallery", sample_id),
                    STRUCTURE_CAPTIONS["gallery"].format(name=name, sample=sample_id)))  # fmt: skip
    tables = [d.table for d in distances if d.name == name and d.table["dist_um"].notna().any()]
    if tables:
        plot_cell_distances_map(map_panels, fig_dir, name, scale_bar=scale_bar)
        out.append((figure_name(name, "cell_distance"),
                    STRUCTURE_CAPTIONS["cell_distance"].format(name=name)))  # fmt: skip
        # Show distances up to the 99th percentile of the outline distances (at least 50 µm,
        # at most the last density band), rounded up to 50 µm.
        values = np.concatenate([t["dist_um"].dropna().to_numpy() for t in tables])
        upper = min(max(50.0, float(np.quantile(values, 0.99))), settings.density_bands_um[-1])
        upper = float(np.ceil(upper / 50) * 50)
        plot_distance_kde(tables, settings.kde_bandwidth_um, upper, fig_dir, name)
        out.append((figure_name(name, "distance_kde"),
                    STRUCTURE_CAPTIONS["distance_kde"].format(name=name)))  # fmt: skip
    mine_density = [d for d in densities if str(d.bands["structure"].iloc[0]) == name]
    if mine_density:
        plot_density(mine_density, fig_dir, name)
        caption = STRUCTURE_CAPTIONS["density"].format(
            name=name, ends=_curve_end_note(mine_density)
        )
        out.append((figure_name(name, "density"), caption))
    return out


def _curve_end_note(densities: list[DensityResult]) -> str:
    """Say where the smooth density estimate stops and why, for the figure caption.

    Parameters
    ----------
    densities
        The density results of one structure name, one per sample.

    Returns
    -------
    str
        One or two sentences; the reader needs them to tell the end of the line from a drop
        in density.
    """
    from anzu.structure_qc import MIN_EXPECTED_CELLS

    ends = []
    for d in densities:
        sample_id = str(d.bands["sample_id"].iloc[0])
        end = d.curve_end_um
        if end is None:
            ends.append(f"{sample_id}: runs to the last band edge")
        elif np.isfinite(end):
            ends.append(f"{sample_id}: ends at {end:.0f} µm")
        else:
            ends.append(f"{sample_id}: no estimate")
    return (
        f"The line stops where the tissue under the kernel would hold fewer than "
        f"{MIN_EXPECTED_CELLS:.0f} cells at the sample's overall density, so that its noise "
        f"stays below about 14% ({'; '.join(ends)}; dotted lines). Farther out there is too "
        "little tissue for a smooth estimate: only the bands are shown, and their error bars "
        "give their uncertainty. The end of the line is not a drop in density."
    )


def _write_density_tables(densities: list[DensityResult], tables: Path) -> None:
    """Write ``tables/structure_density.csv`` (bands) and ``structure_density_curve.csv``.

    Parameters
    ----------
    densities
        Density results of every sample and structure name.
    tables
        The tables folder.
    """
    bands = [d.bands for d in densities]
    curves = [d.curve for d in densities]
    (pd.concat(bands, ignore_index=True) if bands else pd.DataFrame(columns=[
        "sample_id", "structure", "band", "lo_um", "hi_um", "area_mm2", "n_cells",
        "density_per_mm2", "density_se", "relative_density"])).to_csv(
        tables / "structure_density.csv", index=False)  # fmt: skip
    (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(columns=[
        "sample_id", "structure", "distance_um", "density_per_mm2", "relative_density"])).to_csv(
        tables / "structure_density_curve.csv", index=False)  # fmt: skip


def _write_distances(distances: list[CellDistances], tables: Path) -> None:
    """Write ``tables/structure_distances.parquet``: one row per cell and structure name.

    Written also when empty, so a rerun without structures replaces an earlier table.
    Samples are written one after another into one file, so the tables of all samples are
    not held in memory twice.

    Parameters
    ----------
    distances
        Cell distances of every sample and structure name.
    tables
        The tables folder.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tables / "structure_distances.parquet"
    partial = tables / "structure_distances.parquet.partial"
    writer = None
    schema = None
    try:
        for d in distances:
            part = pa.Table.from_pandas(d.table, preserve_index=False)
            if writer is None:
                schema = part.schema
                writer = pq.ParquetWriter(partial, schema)
            writer.write_table(part.cast(schema))
        if writer is None:
            empty = pd.DataFrame({c: pd.Series(dtype=object) for c in DISTANCE_COLUMNS})
            empty.to_parquet(partial, index=False)
    finally:
        if writer is not None:
            writer.close()
    partial.replace(path)


#: Figures of the agreement step, with their report captions.
AGREEMENT_FIGURES: dict[str, str] = {
    "agreement_fold": (
        "Overlap between RNA-positive cells and the same number of top-protein cells, as a "
        "multiple of the overlap expected by chance (dashed line at 1), with bootstrap "
        "confidence intervals. Panels combine the protein compartment with the RNA counted "
        "in the whole cell, or in the matching compartment."
    ),
    "agreement_percentiles": (
        "Protein percentile within the sample (whole cell) for cells with 0, 1, 2, or 3 or "
        "more transcripts of the gene. With agreement, the percentile rises with the count. "
        "Numbers above the boxes are cells per group."
    ),
}


@dataclass
class AgreementRun:
    """Results of the agreement step.

    Parameters
    ----------
    inputs
        Inspection results.
    table
        The agreement table.
    labels
        Label enrichment table (empty without labels).
    findings
        All findings of the step.
    """

    inputs: list[SampleInputs]
    table: pd.DataFrame
    labels: pd.DataFrame
    findings: list[Finding] = field(default_factory=list)


def run_agreement(config: Config) -> AgreementRun:
    """Compare RNA and protein for the configured marker pairs, per sample and compartment.

    Uses the cells that pass the QC filters (``tables/cells_qc.parquet`` from ``anzu qc``)
    and the protein values from ``anzu quantify``. Writes ``tables/agreement.csv``,
    ``tables/agreement_labels.csv`` (when labels and ``agreement.label_markers`` are set),
    the figures and ``results/agreement.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    AgreementRun
        Tables and findings.
    """
    inputs = run_inspect(config, record=False)
    not_needed = _not_needed(config, "agreement")
    if not_needed is not None:
        return AgreementRun(inputs, pd.DataFrame(), pd.DataFrame(), not_needed)
    kept = _keep_earlier(config, "agreement", inputs)
    if kept is not None:
        return AgreementRun(inputs, pd.DataFrame(), pd.DataFrame(), kept)
    start = time.perf_counter()
    tables = folder(config.output_dir, "tables")
    findings: list[Finding] = []
    empty = AgreementRun(inputs, pd.DataFrame(), pd.DataFrame(), findings)
    if not config.marker_pairs:
        findings.append(Finding("warn", "agreement", "no marker_pairs in the configuration"))
    missing = [
        n for n in ("cells_qc.parquet", "protein_mean.parquet") if not (tables / n).is_file()
    ]
    if missing:
        findings.append(Finding("fail", "agreement", f"missing {', '.join(missing)}; run anzu "
                                "quantify and anzu qc first"))  # fmt: skip
    if missing or not config.marker_pairs:
        mark_unfinished(config, "agreement")
        write_json(folder(config.output_dir, "results") / "agreement.json",
                   {"findings": [f.to_dict() for f in findings], "figures": []})  # fmt: skip
        record_step(config, "agreement", time.perf_counter() - start, worst_level(findings))
        build_report(config.output_dir, config.project)
        return empty

    qc = pd.read_parquet(tables / "cells_qc.parquet")
    means = pd.read_parquet(tables / "protein_mean.parquet")
    channel_file = tables / "qc_channels.csv"
    channel_flags = pd.read_csv(channel_file) if channel_file.is_file() else pd.DataFrame()
    genes_wanted = list(dict.fromkeys(p.gene for p in config.marker_pairs))
    settings = config.agreement

    samples: list[SampleData] = []
    label_tables = []
    for sample, inp in zip(config.samples, inputs, strict=True):
        if not sample.has("rna", "protein"):
            # A combined step: only samples with both modalities take part.
            findings.append(_left_out(sample.id, "agreement", sample.modalities,
                                      ("rna", "protein"), "the agreement"))  # fmt: skip
            continue
        if not inp.usable:
            findings.append(Finding("fail", "agreement", "skipped: inputs not usable", sample.id))
            continue
        keep = qc.loc[(qc["sample_id"] == sample.id) & qc["keep"], ["cell_id", "rna_counts"]]
        keep = keep.set_index("cell_id")
        rna = sources_for(sample, inp).rna
        counts = rna.gene_counts(genes_wanted).reindex(keep.index, fill_value=0)
        absent = [g for g in genes_wanted if g not in counts]
        if absent:
            findings.append(
                Finding(
                    "warn", "agreement", f"genes not in the panel: {', '.join(absent)}", sample.id
                )
            )
        try:
            nuclear, cytoplasmic = rna.split_counts(list(counts.columns), settings.min_qv)
            nuclear = nuclear.reindex(keep.index, fill_value=0)
            cytoplasmic = cytoplasmic.reindex(keep.index, fill_value=0)
        except FileNotFoundError:
            nuclear = cytoplasmic = None
            findings.append(Finding("info", "agreement", "no transcripts.parquet; RNA is not "
                                    "split into nuclear and cytoplasmic", sample.id))  # fmt: skip
        sample_means = means[means["sample_id"] == sample.id]
        protein = {
            comp: sample_means[sample_means["compartment"] == comp]
            .set_index("cell_id")
            .reindex(keep.index)
            for comp in ("cell", "nucleus", "cytoplasm")
        }
        flags = {}
        if not channel_flags.empty:
            part = channel_flags[channel_flags["sample_id"] == sample.id]
            flags = dict(zip(part["channel"], part["flags"], strict=True))
        samples.append(SampleData(sample.id, counts, nuclear, cytoplasmic, keep["rna_counts"],
                                  protein, flags))  # fmt: skip
        if sample.labels is not None and settings.label_markers:
            labels = pd.read_csv(sample.labels, dtype={"cell_id": str})
            labels = labels.set_index("cell_id")["label"]
            label_tables.append(label_enrichment(labels, protein["cell"], settings.label_markers,
                                                 settings, sample.id))  # fmt: skip

    table, pair_findings = agreement_table(samples, config.marker_pairs, settings)
    findings += pair_findings
    labels_table = pd.concat(label_tables, ignore_index=True) if label_tables else pd.DataFrame()
    figures = []
    # From here on the results change, until record_step at the end.
    mark_unfinished(config, "agreement")
    if not table.empty:
        table.to_csv(tables / "agreement.csv", index=False)
        fig_dir = folder(config.output_dir, "figures")
        plot_fold_enrichment(table, fig_dir)
        data = {}
        for s in samples:
            for pair in config.marker_pairs:
                if pair.gene in s.counts and pair.protein in s.protein["cell"]:
                    values = s.protein["cell"][pair.protein].to_numpy(float)
                    ok = np.isfinite(values)
                    data[(s.sample_id, f"{pair.gene} / {pair.protein}")] = (
                        s.counts[pair.gene].to_numpy()[ok],
                        percentiles(values[ok]),
                    )
        plot_percentile_bins(data, fig_dir)
        figures = list(AGREEMENT_FIGURES.items())
    if not labels_table.empty:
        labels_table.to_csv(tables / "agreement_labels.csv", index=False)

    main = table[(table["protein_compartment"] == "cell") & (table["rna_compartment"] == "cell")]
    write_json(
        folder(config.output_dir, "results") / "agreement.json",
        {
            "rows": main.replace({np.nan: None}).to_dict(orient="records"),
            "compartments": table.replace({np.nan: None}).to_dict(orient="records"),
            "labels": labels_table.replace({np.nan: None}).to_dict(orient="records"),
            "findings": [f.to_dict() for f in findings],
            "figures": figures,
        },
    )
    record_step(config, "agreement", time.perf_counter() - start, worst_level(findings))
    build_report(config.output_dir, config.project)
    return AgreementRun(inputs, table, labels_table, findings)


#: Figures of the integration step, with their report captions.
INTEGRATION_FIGURES: dict[str, str] = {
    "integration_umaps": (
        "UMAP of each neighbor graph, colored by its clusters (left; every cluster numbered, "
        "colors as in scanpy up to 20 clusters) and by sample (right). Samples that "
        "separate on the right point to differences between sections."
    ),
    "integration_contingency": (
        "How clusterings overlap: the fraction of each row cluster that falls in each "
        "column cluster. A row spread over several columns is split by the other clustering."
    ),
    "integration_markers": (
        "Mean scaled RNA (top genes per cluster) and normalized protein per joint cluster."
    ),
    "integration_weights": (
        "WNN weight of the RNA modality per cell (the protein weight is one minus it), per "
        "joint cluster and per external label. Below 0.5, protein describes those cells "
        "better than RNA."
    ),
    "integration_spatial": (
        "Joint clusters at the cells' positions in each section (legend on the right; colors "
        "as on the UMAP)."
    ),
    "integration_subclusters": (
        "Each subcluster of a split cluster (color) against the rest of its cluster (light "
        "gray) and all other cells (dark gray), per section. A subcluster in its own "
        "rectangular blocks follows the acquisition tiles; a regional one may be a real "
        "state. The concentration measures how differently it is spread over the tissue "
        "than its cluster (0 to 1); subclusters from refine.flag_concentration on are "
        "labeled a suspected tiling artifact."
    ),
    "integration_counts_area": (
        "Gene counts against cell area, with each RNA cluster's median. Clusters that differ "
        "in counts per area lose that difference under library-size normalization; "
        "rna.normalization.size_factor: area keeps it."
    ),
}


@dataclass
class IntegrateRun:
    """Results of the integration step.

    Parameters
    ----------
    inputs
        Inspection results.
    result
        Integration results, or None when the inputs were missing.
    findings
        All findings of the step.
    """

    inputs: list[SampleInputs]
    result: IntegrationResult | None
    findings: list[Finding] = field(default_factory=list)


def _harmony_key(modality: str, requested: str, n_sections: int,
                 findings: list[Finding]) -> str | None:  # fmt: skip
    """Whether to run Harmony on one modality, as the ``obs`` column of the sections.

    Harmony corrects differences between sections, so it needs at least two of them and the
    optional harmonypy package. When either is missing the modality is clustered without
    correction and a finding says why (a failure for the missing package, because the user
    asked for something that did not happen).

    Parameters
    ----------
    modality
        ``"rna"`` or ``"protein"``, for the messages.
    requested
        The setting: ``"harmony"`` or ``"none"``.
    n_sections
        Number of sections (samples) among the clustered cells.
    findings
        List the findings are appended to.

    Returns
    -------
    str or None
        ``"sample_id"`` when Harmony should run, otherwise None.
    """
    if requested != "harmony":
        return None
    label = "RNA" if modality == "rna" else "protein"
    if n_sections < 2:
        findings.append(Finding("info", "integrate", f"{modality}.batch_correction: harmony "
                                "not applied: only one section"))  # fmt: skip
        return None
    if importlib.util.find_spec("harmonypy") is None:
        findings.append(Finding("fail", "integrate", f"{modality}.batch_correction: harmony "
                                "needs harmonypy (pip install anzu-spatial[harmony]); "
                                f"{label} clustered without correction"))  # fmt: skip
        return None
    return "sample_id"


def _mixed_segmentations(protein_samples: list[tuple]) -> list[Finding]:
    """Warn when protein values come from cells that were outlined in different ways.

    The mean intensity of a cell depends on how large its outline is drawn, so cells from
    two segmentations can form separate clusters for that reason alone.

    Parameters
    ----------
    protein_samples
        (sample configuration, inspection result) of the samples with a protein image.

    Returns
    -------
    list of Finding
        One warning, or none.
    """
    xenium = [s.id for s, _ in protein_samples if s.has("rna")]
    from_file = [s.id for s, _ in protein_samples if not s.has("rna")]
    if not xenium or not from_file:
        return []
    return [Finding("warn", "integrate", (
        f"the cells come from different segmentations: Xenium ({', '.join(xenium)}) and outline "
        f"files ({', '.join(from_file)}). Cell size affects mean intensities, so check that the "
        "protein clusters do not simply separate these samples"))]  # fmt: skip


def _check_stability(graphs: dict[str, tuple], settings: IntegrationConfig,
                     findings: list[Finding]) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """Repeat every clustering with other random seeds, and warn when the clusters change.

    Parameters
    ----------
    graphs
        Per clustering (a key of ``CLUSTERINGS``): its neighbor graph, the cluster per cell
        and the Leiden resolution.
    settings
        Integration settings.
    findings
        List the findings are appended to: per clustering a warning when it is unstable,
        otherwise the result.

    Returns
    -------
    tuple
        One row per clustering, and one row per cluster (see
        :func:`anzu.integrate.clustering_stability`), each with the column ``clustering``.
        By the limits in the settings, ``stable`` says whether a clustering is stable,
        ``unstable_clusters`` lists its clusters that are not, and ``found_again`` is the
        same per cluster. Empty when the check is off.
    """
    limits = settings.stability
    if limits.n_repeats == 0:
        return pd.DataFrame(), pd.DataFrame()
    rows, tables = [], []
    for key, (graph, labels, resolution) in graphs.items():
        row, table = clustering_stability(graph, labels, resolution, settings)
        table["found_again"] = table["overlap_mean"] >= limits.min_overlap
        weak = table[~table["found_again"]]
        stable = row["ari_mean"] >= limits.min_ari
        share = float(weak["n_cells"].sum() / table["n_cells"].sum())
        rows.append({"clustering": key, **row, "stable": stable,
                     "unstable_clusters": ", ".join(weak["cluster"]),
                     "cells_in_unstable": share})  # fmt: skip
        tables.append(table.assign(clustering=key)[["clustering", *table.columns]])
        name = CLUSTERINGS[key]
        values = (f"mean adjusted Rand index (ARI) {row['ari_mean']:.2f} between the clusters "
                  f"and {row['n_repeats']} repeats with other random seeds")  # fmt: skip
        if stable:
            text = f"{name} clusters are stable: {values}"
            if len(weak):
                text += f"; except (found again only in part): {', '.join(weak['cluster'])}"
            findings.append(Finding("info", "integrate", text))
        else:
            findings.append(Finding("warn", "integrate", (
                f"{name} clusters depend on the random seed: {values} (warning below "
                f"{limits.min_ari:.2f}). The cells do not seem to form clear groups, so "
                "do not draw conclusions from single clusters; the report lists how well each "
                "cluster is found again")))  # fmt: skip
    return pd.DataFrame(rows), pd.concat(tables, ignore_index=True)


def run_integrate(config: Config) -> IntegrateRun:
    """Normalize, cluster each modality, cluster jointly, compare, and write ``anzu.h5mu``.

    Uses the cells that pass the filters of every modality their sample has (``anzu qc``),
    the protein values (``anzu quantify``) and the background estimates of the
    channel checks. Each modality is clustered on the samples that have it; the joint
    methods use the cells of the samples that have both, and the samples left out are
    listed. Protein channels used for clustering are those measured in every
    sample with a protein image, minus ``channels.exclude`` and the nuclear channels. When
    the samples have structures, the distances of ``anzu structures``
    (``tables/structure_distances.parquet``) are added to the cell table as
    ``<name>_dist_um`` and so on. Writes ``anzu.h5mu``, ``tables/clusters.parquet``,
    ``tables/clustering_metrics.csv``, ``tables/stability_clusterings.csv``,
    ``tables/stability_clusters.csv``, ``tables/joint_additions.csv``,
    ``tables/protein_normalization.csv``, the figures and ``results/integrate.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    IntegrateRun
        Inspection results, integration results and findings.
    """
    import mudata as md

    inputs = run_inspect(config, record=False)
    kept = _keep_earlier(config, "integrate", inputs)
    if kept is not None:
        return IntegrateRun(inputs, None, kept)
    start = time.perf_counter()
    tables = folder(config.output_dir, "tables")
    results_dir = folder(config.output_dir, "results")
    findings: list[Finding] = []
    usable = [(s, i) for s, i in zip(config.samples, inputs, strict=True) if i.usable]
    for sample, info in zip(config.samples, inputs, strict=True):
        if not info.usable:
            findings.append(Finding("fail", "integrate", "skipped: the inputs are not usable "
                                    "(see Inputs)", sample.id))  # fmt: skip
    # Which samples take part in each modality.
    rna_samples = [(s, i) for s, i in usable if s.has("rna")]
    protein_samples = [(s, i) for s, i in usable if s.has("protein")]
    needed = ["cells_qc.parquet", "cells.parquet"]
    if protein_samples:
        needed += ["protein_mean.parquet", "qc_channels.csv"]
    missing = [n for n in needed if not (tables / n).is_file()]
    if missing:
        first = "anzu quantify and anzu qc" if protein_samples else "anzu qc"
        findings.append(Finding("fail", "integrate", f"missing {', '.join(missing)}; run "
                                f"{first} first"))  # fmt: skip
    elif not usable:
        findings.append(Finding("fail", "integrate", "no sample has usable inputs; nothing to "
                                "cluster"))  # fmt: skip
    if missing or not usable:
        mark_unfinished(config, "integrate")
        write_json(results_dir / "integrate.json",
                   {"findings": [f.to_dict() for f in findings], "figures": []})  # fmt: skip
        record_step(config, "integrate", time.perf_counter() - start, "fail")
        build_report(config.output_dir, config.project)
        return IntegrateRun(inputs, None, findings)
    settings = config.integration

    # Cells: those that pass the filters of their sample's modalities, with positions and
    # areas.
    qc = pd.read_parquet(tables / "cells_qc.parquet")
    qc = qc[qc["keep"] & qc["sample_id"].isin([s.id for s, _ in usable])].set_index("cell_key")
    positions = pd.read_parquet(tables / "cells.parquet").set_index("cell_key")
    counts = [c for c in ("rna_counts", "rna_genes") if c in qc]  # absent without any RNA
    cells = qc[["sample_id", "cell_id", *counts, "cell_area_um2"]].join(
        positions[["centroid_x_um", "centroid_y_um"]]
    )
    findings += _mixed_segmentations(protein_samples)
    labels = []
    for sample, _ in usable:
        if sample.labels is not None:
            frame = pd.read_csv(sample.labels, dtype={"cell_id": str})
            frame.index = make_cell_keys(sample.id, frame["cell_id"])
            labels.append(frame["label"].astype(str))
    if labels:
        cells["label"] = pd.concat(labels).reindex(cells.index)
    # Distances to structures, one column set per structure name.
    # Only when the configuration has structures, so a table left by an earlier run with
    # other settings is not picked up. A later structures run replaces these columns in
    # anzu.h5mu itself, so changing the structures does not rerun this step.
    # They go into the shared cell table only (below), not into those of the modalities.
    distances_path = tables / "structure_distances.parquet"
    distances = None
    if any(s.structures for s, _ in usable) and distances_path.is_file():
        distances = pd.read_parquet(distances_path)

    # RNA: the full gene tables of the samples with transcriptomics, for the kept cells.
    rna = None
    if rna_samples:
        parts = []
        for sample, info in rna_samples:
            table = sources_for(sample, info).rna.counts()
            table.obs_names = make_cell_keys(sample.id, table.obs["cell_id"].astype(str))
            parts.append(table[table.obs_names.isin(cells.index)].copy())
            del table
        genes = sorted(set.intersection(*(set(p.var_names) for p in parts)))
        if any(len(p.var_names) != len(genes) for p in parts):
            findings.append(Finding("warn", "integrate", "samples have different gene panels; "
                                    f"using the {len(genes)} genes they share"))  # fmt: skip
        joined = ad_concat([p[:, genes] for p in parts])
        # RNA cells first, in the order of the gene tables; cells of samples without RNA
        # after them.
        rest = cells.index[~cells.index.isin(joined.obs_names)]
        cells = cells.loc[joined.obs_names.append(rest)]
        rna = build_rna(joined, cells.loc[joined.obs_names], config.rna.normalization)

    # Protein: channels measured in every sample with a protein image, minus excluded and
    # nuclear channels.
    protein = None
    normalization = pd.DataFrame()
    channels: list[str] = []
    per_comp: dict[str, pd.DataFrame] = {}
    value_columns: list[str] = []
    background = pd.DataFrame()
    if protein_samples:
        pcells = cells[cells["sample_id"].isin([s.id for s, _ in protein_samples])]
        means = pd.read_parquet(tables / "protein_mean.parquet")
        means = means[means["cell_key"].isin(pcells.index)]
        per_comp = {
            comp: means[means["compartment"] == comp].set_index("cell_key").reindex(pcells.index)
            for comp in ("cell", "nucleus", "cytoplasm")
        }
        value_columns = [c for c in means.columns if c not in ("cell_key", "sample_id", "cell_id",
                                                               "compartment")]  # fmt: skip
        nuclear = {s.protein.nuclear_channel for s, _ in protein_samples}
        measured_everywhere = [
            c for c in value_columns
            if per_comp["cell"].groupby(pcells["sample_id"])[c]
            .apply(lambda v: v.notna().any()).all()
        ]  # fmt: skip
        channels = [c for c in measured_everywhere
                    if c not in config.channels.exclude and c not in nuclear]  # fmt: skip
        left_out = sorted(set(value_columns) - set(measured_everywhere))
        if left_out:
            findings.append(Finding("info", "integrate", "channels not measured in every "
                                    "sample are left out of clustering: "
                                    f"{', '.join(left_out)}"))  # fmt: skip
        findings.append(Finding("info", "integrate", f"protein clustering uses {len(channels)} "
                                f"channels: {', '.join(channels)}"))  # fmt: skip
        background = pd.read_csv(tables / "qc_channels.csv").set_index(["sample_id", "channel"])
        integer = all(np.issubdtype(np.dtype(i.protein.dtype), np.integer)
                      for _, i in protein_samples)  # fmt: skip
        protein, normalization = build_protein(per_comp, channels,
                                               config.channels.analysis_compartment, pcells,
                                               background, config.protein, integer)  # fmt: skip

    # Per-modality clustering. Harmony, when asked for, corrects each modality's principal
    # components across the sections that modality has; RNA and protein are set separately.
    both = rna is not None and protein is not None
    wnn = settings.joint == "wnn" and both
    rna_harmony = protein_harmony = None
    if rna is not None:
        rna_harmony = _harmony_key("rna", config.rna.batch_correction,
                                   int(rna.obs["sample_id"].nunique()), findings)  # fmt: skip
    if protein is not None:
        protein_harmony = _harmony_key("protein", config.protein.batch_correction,
                                       int(protein.obs["sample_id"].nunique()),
                                       findings)  # fmt: skip
    if rna is not None:
        embed_and_cluster(rna, settings.n_pcs_rna, settings, settings.leiden_resolution.rna,
                          harmony_key=rna_harmony, wnn=wnn)  # fmt: skip
    if protein is not None:
        embed_and_cluster(protein, settings.n_pcs_protein, settings,
                          settings.leiden_resolution.protein, harmony_key=protein_harmony,
                          wnn=wnn)  # fmt: skip
    mods = {name: mod for name, mod in (("rna", rna), ("protein", protein)) if mod is not None}
    # What the stability check needs of every clustering: its graph, clusters and resolution.
    # The refined clusters have no graph; they are as stable as those of their anchor, and
    # each split has a stability test of its own.
    resolutions = settings.leiden_resolution
    graphs = {f"{name}:leiden": (mod.obsp["connectivities"], mod.obs["leiden"],
                                 getattr(resolutions, name))
              for name, mod in mods.items()}  # fmt: skip
    with warnings.catch_warnings():
        # A gene and a protein channel can share a name (CD68 in both); each modality keeps
        # its own names, which MuData allows but warns about.
        warnings.filterwarnings("ignore", message="var_names are not unique")
        mdata = md.MuData(mods)
    mdata.obs = with_distance_columns(mdata.obs.join(cells, how="left"), distances)
    rna_values = protein_values = None
    if rna is not None:
        rna_values = pd.DataFrame(np.asarray(rna.X), index=rna.obs_names, columns=rna.var_names)
    if protein is not None:
        protein_values = pd.DataFrame(protein.X, index=protein.obs_names,
                                      columns=protein.var_names)  # fmt: skip

    # Joint clustering, on the cells of the samples that have both modalities.
    # When every sample has both, that is every cell and the whole data is used directly.
    main = "rna:leiden" if rna is not None else "protein:leiden"
    shared = pd.Index([])
    jdata = None
    refinement = None
    spatial = pd.DataFrame()
    if both:
        shared = rna.obs_names[rna.obs_names.isin(protein.obs_names)]
        for sample, _ in usable:
            if not sample.has("rna", "protein"):
                findings.append(_left_out(sample.id, "integrate", sample.modalities,
                                          ("rna", "protein"), "the joint clustering"))  # fmt: skip
    if len(shared):
        whole = len(shared) == rna.n_obs == protein.n_obs
        jdata = mdata if whole else joint_subset(rna, protein, shared, settings, wnn)
        jcells = cells.loc[jdata.obs_names]
        jrna = jdata["rna"]
        values = {"rna": rna_values.loc[jdata.obs_names],
                  "protein": protein_values.loc[jdata.obs_names]}  # fmt: skip
        graph = joint_concat(jdata, settings)  # always: the baseline
        graphs["leiden_concat"] = (graph, jdata.obs["leiden_concat"], resolutions.joint)
        main = {"refine": "leiden_refined", "wnn": "leiden_wnn", "concat_pca": "leiden_concat",
                "mofa": "leiden_mofa"}[settings.joint]  # fmt: skip
        if settings.joint == "mofa":
            try:
                graph = joint_mofa(jdata, settings)
                graphs["leiden_mofa"] = (graph, jdata.obs["leiden_mofa"], resolutions.joint)
            except ImportError:
                findings.append(Finding("fail", "integrate", "joint: mofa needs mofapy2 (pip "
                                        "install anzu-spatial[mofa]); using concatenated PCA "
                                        "instead"))  # fmt: skip
                main = "leiden_concat"
        if settings.joint == "wnn":
            joint_wnn(jdata, settings)
            graphs["leiden_wnn"] = (jdata.obsp["wnn_connectivities"], jdata.obs["leiden_wnn"],
                                    resolutions.joint)  # fmt: skip
            findings += wnn_weight_findings(jdata.obs["rna:mod_weight"], jrna.obs["leiden"],
                                            jdata["protein"].obs["leiden"])  # fmt: skip
        if settings.joint == "refine":
            anchor = choose_anchor(rna.n_vars, protein.n_vars, settings.refine.anchor)
            other = "protein" if anchor == "rna" else "rna"
            calls, gating = None, pd.DataFrame()
            if settings.refine.mode == "markers":
                if other == "protein" and settings.refine.gating == "reference":
                    # Raw cell means of the analysis compartment, for every channel: control
                    # channels may be excluded from clustering and still serve as a
                    # reference. Each channel in its own analysis compartment, as in
                    # normalization.
                    where = config.channels.analysis_compartment
                    raw = pd.DataFrame({
                        c: per_comp[where.get(c, where["default"])][c] for c in value_columns
                    }, index=per_comp["cell"].index).loc[jcells.index]  # fmt: skip
                    for channel, control in settings.refine.controls.items():
                        if channel not in channels:
                            findings.append(Finding("warn", "integrate", (
                                f"refine.controls: {channel} is not a clustering channel; its "
                                "control is not used")))  # fmt: skip
                        elif control not in raw.columns:
                            findings.append(Finding("warn", "integrate", (
                                f"refine.controls: control channel {control} for {channel} "
                                "does not exist; the cluster reference is used "
                                "instead")))  # fmt: skip
                    calls, gating = gate_by_reference(raw, channels, jdata[anchor].obs["leiden"],
                                                      jcells["sample_id"].to_numpy(),
                                                      settings.refine)  # fmt: skip
                elif other == "protein":
                    calls, gating = gate_protein(
                        values["protein"],
                        jcells["sample_id"].to_numpy(),
                        settings.refine.min_separation,
                        settings.seed,
                    )
                else:
                    calls = rna_calls(jrna.layers["counts"], list(jrna.var_names),
                                      jrna.obs_names, settings.refine.rna_min_count)  # fmt: skip
            unknown = [m for m in settings.refine.exclude_markers
                       if m not in values[other].columns]  # fmt: skip
            if settings.refine.mode == "markers" and unknown:
                findings.append(Finding("warn", "integrate", (
                    f"refine.exclude_markers: {', '.join(unknown)} not among the "
                    f"{'genes' if other == 'rna' else 'clustering channels'}; "
                    "ignored")))  # fmt: skip
            refinement = refine(jdata[anchor].obs["leiden"], jdata[other].obsm["X_pca"],
                                values[other], jcells["sample_id"], settings, anchor,
                                calls)  # fmt: skip
            refinement.gating = gating
            jdata.obs["leiden_refined"] = refinement.labels
            n_split = int(refinement.table["split"].sum())
            findings.append(Finding("info", "integrate", (
                f"refinement ({anchor.upper() if anchor == 'rna' else anchor} anchor, "
                f"{settings.refine.mode} mode): {n_split} of {len(refinement.table)} anchor "
                f"clusters split by {other.upper() if other == 'rna' else other}, giving "
                f"{refinement.labels.nunique()} clusters")))  # fmt: skip
            # Spatial check of the subclusters: tile seams recur in every section, so the
            # sample check does not catch them. Flagged subclusters are kept and shown on a
            # map.
            if not refinement.subclusters.empty:
                flags = background["flags"].fillna("").astype(str)
                tiled = {}
                for (sample, channel), text in flags.items():
                    if "suspected tiling" in text:
                        tiled.setdefault(str(sample), set()).add(str(channel))
                spatial = spatial_check(refinement, jcells[["centroid_x_um", "centroid_y_um"]]
                                        .to_numpy(float), jcells["sample_id"], tiled,
                                        settings.refine, settings.seed)  # fmt: skip
                subs = refinement.subclusters
                flagged = subs[subs["suspected_tiling_artifact"]]
                if len(flagged):
                    findings.append(Finding("warn", "integrate", (
                        f"suspected tiling artifact in {len(flagged)} subcluster(s): "
                        f"{', '.join(flagged['subcluster'])} sit in other blocks of tissue than "
                        "the rest of their cluster, as tile seams or regional staining make "
                        "them; they are kept, so check their maps (a regional cell state looks "
                        "the same)")))  # fmt: skip
        if jdata is not mdata:
            merge_joint(mdata, jdata)
        mdata.obs["joint_cluster"] = mdata.obs[main]
    xy = ["centroid_x_um", "centroid_y_um"]
    mdata.obsm["spatial"] = cells.loc[mdata.obs_names, xy].to_numpy()
    mdata.uns["anzu"] = {"joint_method": main, "version": package_versions()["anzu"],
                         "modalities": list(mods)}  # fmt: skip
    if protein is not None:
        mdata.uns["anzu"]["protein_channels"] = channels
    if refinement is not None:
        mdata.uns["anzu"]["refine_anchor"] = refinement.anchor
        mdata.uns["anzu"]["refine_mode"] = refinement.mode

    # Comparison. Each pair of clusterings is compared on the cells both cover.
    columns = {}
    if rna is not None:
        columns["rna:leiden"] = rna.obs["leiden"]
    if protein is not None:
        columns["protein:leiden"] = protein.obs["leiden"]
    obs = pd.DataFrame(columns, index=mdata.obs_names)
    for key in ("leiden_refined", "leiden_wnn", "leiden_concat", "leiden_mofa"):
        if key in mdata.obs:
            obs[key] = mdata.obs[key]
    if "label" in cells:
        obs["label"] = cells["label"]
    metrics = compare_clusterings(obs, list(obs.columns))
    stability, cluster_stability = _check_stability(graphs, settings, findings)
    additions = pd.DataFrame()
    if len(shared):
        additions = joint_additions(obs.loc[shared, main], obs.loc[shared, "rna:leiden"],
                                    obs.loc[shared, "protein:leiden"],
                                    rna_values.loc[shared], protein_values.loc[shared])  # fmt: skip

    # Outputs. From here on the results change, until record_step at the end. Not marked
    # earlier: a stop during the clustering changes nothing.
    mark_unfinished(config, "integrate")
    clusters = obs.copy()
    clusters.insert(0, "sample_id", cells["sample_id"])
    clusters.insert(1, "cell_id", cells["cell_id"])
    if "rna:mod_weight" in mdata.obs:
        clusters["rna_weight"] = mdata.obs["rna:mod_weight"]
    clusters.rename_axis("cell_key").reset_index().to_parquet(tables / "clusters.parquet",
                                                              index=False)  # fmt: skip
    metrics.to_csv(tables / "clustering_metrics.csv", index=False)
    for table, file_name in ((stability, "stability_clusterings.csv"),
                             (cluster_stability, "stability_clusters.csv")):  # fmt: skip
        if table.empty:  # the check is off: leave no table of an earlier run
            (tables / file_name).unlink(missing_ok=True)
        else:
            table.to_csv(tables / file_name, index=False)
    additions.to_csv(tables / "joint_additions.csv", index=False)
    if protein is not None:
        normalization.to_csv(tables / "protein_normalization.csv", index=False)
    if refinement is not None:
        refinement.table.to_csv(tables / "refinement.csv", index=False)
        if not refinement.gating.empty:
            refinement.gating.to_csv(tables / "marker_gating.csv", index=False)
        if not refinement.subclusters.empty:
            refinement.subclusters.drop(columns="driver_features").to_csv(
                tables / "refinement_subclusters.csv", index=False
            )
            spatial.to_csv(tables / "refinement_spatial.csv", index=False)
    if rna is not None:
        store_normalized(rna)  # the scaled matrix is dense; keep counts and normalized values
    write_mudata(mdata, Path(config.output_dir) / "anzu.h5mu")

    # Figures. The main clustering is the joint one when there is one, else the clustering
    # of the run's only modality.
    fig_dir = folder(config.output_dir, "figures")
    joint = jdata is not None
    main_labels = obs[main].dropna()
    main_cells = cells.loc[main_labels.index]
    captions = dict(INTEGRATION_FIGURES)
    if not joint:
        name = CLUSTERINGS[main]
        captions["integration_markers"] = (f"Mean scaled values per {name} cluster (top genes "
                                           "per cluster).")  # fmt: skip
        captions["integration_spatial"] = (f"{name} clusters at the cells' positions in each "
                                           "section (legend on the right; colors as on the "
                                           "UMAP).")  # fmt: skip
    figures = []
    if settings.umap:
        panels = []
        if rna is not None:
            panels.append(("RNA", rna.obsm["X_umap"], rna.obs["leiden"],
                           cells.loc[rna.obs_names, "sample_id"]))  # fmt: skip
        if protein is not None:
            panels.append(("protein", protein.obsm["X_umap"], protein.obs["leiden"],
                           cells.loc[protein.obs_names, "sample_id"]))  # fmt: skip
        if joint:
            # The refined clusters have no graph of their own: show them on the anchor's UMAP.
            joint_umap = (jdata[refinement.anchor].obsm["X_umap"] if refinement is not None
                          else jdata.obsm[f"X_umap_{main.removeprefix('leiden_')}"])  # fmt: skip
            panels.append((CLUSTERINGS[main], joint_umap, obs.loc[jdata.obs_names, main],
                           jcells["sample_id"]))  # fmt: skip
        plot_umaps(panels, fig_dir)
        figures.append(("integration_umaps", captions["integration_umaps"]))
    if joint:
        on = obs.loc[shared]
        plot_contingency(
            [
                ("RNA", on["rna:leiden"], "joint", on[main]),
                ("protein", on["protein:leiden"], "joint", on[main]),
                ("RNA", on["rna:leiden"], "protein", on["protein:leiden"]),
            ],
            fig_dir,
        )
        figures.append(("integration_contingency", captions["integration_contingency"]))
    # Protein columns only where every cell of the main clustering has protein values.
    marker_protein = protein is not None and (joint or rna is None)
    plot_markers(
        main_labels,
        None if rna is None else rna_values.loc[main_labels.index],
        protein_values.loc[main_labels.index] if marker_protein else None,
        3,
        fig_dir,
        "joint cluster" if joint else f"{CLUSTERINGS[main]} cluster",
    )
    figures.append(("integration_markers", captions["integration_markers"]))
    if "rna:mod_weight" in mdata.obs:
        weight = mdata.obs.loc[shared, "rna:mod_weight"].to_numpy()
        plot_weights(obs.loc[shared, main], weight, fig_dir,
                     cells.loc[shared, "label"] if "label" in cells else None)  # fmt: skip
        figures.append(("integration_weights", captions["integration_weights"]))
    plot_spatial(main_labels, main_cells[["centroid_x_um", "centroid_y_um"]].to_numpy(),
                 main_cells["sample_id"], fig_dir, scale_bar=config.figures.scale_bar)  # fmt: skip
    figures.append(("integration_spatial", captions["integration_spatial"]))
    for kind, mod, what in (("rna", rna, "RNA clusters at the cells' positions in every section "
                             "with transcriptomics"),
                            ("protein", protein, "Protein clusters at the cells' positions in "
                             "every section with a protein image")):  # fmt: skip
        if joint and len(shared) < mod.n_obs:
            # Some samples are not in the joint clustering: show their own clusters as well.
            own = cells.loc[mod.obs_names]
            plot_spatial(mod.obs["leiden"], own[["centroid_x_um", "centroid_y_um"]].to_numpy(),
                         own["sample_id"], fig_dir, scale_bar=config.figures.scale_bar,
                         file_name=f"integration_spatial_{kind}")  # fmt: skip
            figures.append((f"integration_spatial_{kind}",
                            f"{what}, including the sections left out of the joint "
                            "clustering."))  # fmt: skip
    if refinement is not None and not refinement.subclusters.empty:
        plot_subclusters(refinement.labels, jcells[["centroid_x_um", "centroid_y_um"]].to_numpy(),
                         jcells["sample_id"], refinement.subclusters, fig_dir,
                         scale_bar=config.figures.scale_bar)  # fmt: skip
        figures.append(("integration_subclusters", captions["integration_subclusters"]))
    if rna is not None:
        rna_cells = cells.loc[rna.obs_names]
        plot_counts_vs_area(rna.obs["leiden"], rna_cells["rna_counts"].to_numpy(float),
                            rna_cells["cell_area_um2"].to_numpy(float), fig_dir)  # fmt: skip
        figures.append(("integration_counts_area", captions["integration_counts_area"]))
    # Report order, as in INTEGRATION_FIGURES (the extra maps per modality after the others).
    order = [*INTEGRATION_FIGURES, "integration_spatial_rna", "integration_spatial_protein"]
    figures.sort(key=lambda f: order.index(f[0]))

    summary = {
        "n_cells": int(mdata.n_obs),
        "n_genes": None if rna is None else int(rna.n_vars),
        "n_channels": None if protein is None else len(channels),
        "joint_method": CLUSTERINGS[main] if joint else None,
        "rna_normalization": None if rna is None else config.rna.normalization.size_factor,
        "protein_transform": None if protein is None else config.protein.transform,
        # What was applied (not only what was asked for): "harmony" or "none" per modality.
        "batch_correction": "harmony" if protein_harmony else "none",
        "rna_batch_correction": "harmony" if rna_harmony else "none",
        "clusterings": {CLUSTERINGS.get(c, c): int(obs[c].nunique()) for c in obs.columns},
        # Cells per modality and in the joint clustering (they differ when samples have
        # different modalities).
        "cells_by_modality": {name: int(mod.n_obs) for name, mod in mods.items()},
    }
    if joint:
        summary["cells_by_modality"]["joint"] = len(shared)
    if "rna:mod_weight" in mdata.obs:
        summary["median_rna_weight"] = float(np.nanmedian(mdata.obs["rna:mod_weight"]))
    if refinement is not None:
        summary["refine_anchor"] = refinement.anchor
        summary["refine_mode"] = refinement.mode
        if refinement.mode == "markers" and settings.refine.exclude_markers:
            summary["refine_exclude_markers"] = list(settings.refine.exclude_markers)
    findings.append(
        Finding(
            "pass",
            "integrate",
            f"{summary['n_cells']:,} cells clustered; "
            + ", ".join(
                f"{k} {v} clusters" for k, v in summary["clusterings"].items() if k != "label"
            ),
        )
    )
    seconds = time.perf_counter() - start
    write_json(results_dir / "integrate.json", {
        "summary": summary,
        "metrics": metrics.replace({np.nan: None}).to_dict(orient="records"),
        "stability": stability.to_dict(orient="records"),
        "stability_limits": settings.stability.model_dump(),
        "additions": additions.to_dict(orient="records"),
        "refinement": ([] if refinement is None
                       else refinement.table.replace({np.nan: None}).to_dict(orient="records")),
        "gating": ([] if refinement is None or refinement.gating.empty
                   else refinement.gating.replace({np.nan: None}).to_dict(orient="records")),
        "gating_method": (None if refinement is None or refinement.gating.empty
                          else settings.refine.gating),
        "subclusters": ([] if refinement is None else refinement.subclusters
                        .drop(columns="driver_features").replace({np.nan: None})
                        .to_dict(orient="records")),
        "findings": [f.to_dict() for f in findings],
        "figures": figures,
        "names": CLUSTERINGS,
    })  # fmt: skip
    record_step(
        config, "integrate", seconds, worst_level(findings), {"peak_memory": peak_memory_gb()}
    )
    build_report(config.output_dir, config.project)
    return IntegrateRun(
        inputs, IntegrationResult(mdata, metrics, additions, normalization, findings), findings
    )


def write_mudata(mdata: object, path: Path) -> None:
    """Write a MuData file with gzip compression, replacing an existing one only at the end.

    A stop or an error while writing leaves the old file as it was
    (:func:`anzu.outputs.replacing`).

    gzip (level 4) about halves the file for a few seconds more writing. It is the HDF5
    compression that every reader supports, including R's rhdf5 and hdf5r.

    Parameters
    ----------
    mdata
        The MuData object.
    path
        Output file (``.h5mu``).
    """
    with warnings.catch_warnings():
        # A gene and a protein channel can share a name (CD68 in both); MuData warns.
        warnings.filterwarnings("ignore", message="var_names are not unique")
        with replacing(path) as partial:
            mdata.write(partial, compression="gzip", compression_opts=4)


def ad_concat(parts: list) -> object:
    """Concatenate AnnData objects along cells (same genes), keeping their cell names.

    Parameters
    ----------
    parts
        AnnData objects with the same variables.

    Returns
    -------
    anndata.AnnData
        One object with all cells.
    """
    import anndata as ad

    return ad.concat(parts, join="inner", merge="same")


# ---- Proximity to structures (part A) ----------------------------------------------------

#: Report captions of the proximity figures, per kind.
PROXIMITY_CAPTIONS: dict[str, str] = {
    "clusters": (
        "Cells of each cluster per mm² of tissue by distance to the nearest structure, "
        "relative to the cluster's density over the whole stained region (1: as dense as "
        "anywhere; log scale). Thin lines: each donor; thick line: all donors (mean of the "
        "log values); dashed gray: all cells together; diamonds: inside structures. Where "
        "a cluster's line runs above the gray line, its share of the cells is raised. A donor "
        "with none of these cells at a place has no line or diamond there. The thick line "
        "follows the same donors along its whole length. It is missing where half or more of "
        "the donors with enough tissue have none of these cells (possible depletion, not "
        "missing data), or where too few donors have a value. Titles: the cells of the "
        "cluster that are counted, without cells outside the stained region and censored "
        "cells, so a cluster can have fewer than in the clustering, or none."
    ),
    "genes_heatmap": (
        "The genes whose share of all transcripts is most raised (top) and most lowered "
        "(bottom) at the structures' edge, all donors together, by distance; the left "
        "column is inside the structures. Transcripts are counted by their own position, "
        "without cell segmentation. 1: the same share as over the whole region. Hatched: no "
        "average, because half or more of the donors with enough tissue have no transcripts "
        "of the gene there (possible depletion, not missing data) or too few donors have a "
        "value. Averages leave out donors without transcripts; see the column note in "
        "tables/proximity_summary.csv."
    ),
    "genes": (
        "The same genes per donor (thin lines) and all donors together (thick line): each "
        "gene's share of all transcripts by distance, relative to its share over the region "
        "(log scale); diamonds: inside structures. A donor without transcripts of the gene at "
        "a place has no line or diamond there. The thick line is missing where the heatmap is "
        "hatched."
    ),
}


@dataclass
class ProximityRun:
    """Results of the proximity step.

    Parameters
    ----------
    inputs
        Inspection results.
    curves
        ``tables/proximity_curves.parquet`` (empty when nothing was counted).
    summary
        ``tables/proximity_summary.csv``.
    findings
        All findings of the step.
    """

    inputs: list[SampleInputs]
    curves: pd.DataFrame = field(default_factory=pd.DataFrame)
    summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    findings: list[Finding] = field(default_factory=list)


def _clusterings(path: Path, wanted: list[str] | None,
                 joint: str) -> tuple[dict[str, pd.Series], list[str]]:  # fmt: skip
    """Read the cluster columns of the cell table of ``anzu.h5mu``.

    Parameters
    ----------
    path
        The MuData file.
    wanted
        ``proximity.clusterings``: short names (rna, protein, joint) or column names; None
        for every clustering in the file.
    joint
        ``integration.joint``, which decides the column of ``joint``.

    Returns
    -------
    tuple
        Clusters per column (indexed by ``cell_key``) and the requested ones not found.

    Raises
    ------
    DamagedFileError
        When the file is damaged or incomplete.
    """
    import h5py
    from anndata.io import read_elem

    from anzu.integrate import CLUSTERINGS

    if not path.is_file():
        return {}, list(wanted or [])
    with reading(path), h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        # Each modality's own clustering is in its own cell table (MuData names it
        # "<modality>:leiden" when the file is read with mudata).
        for modality in f.get("mod", {}):
            mod_obs = read_elem(f[f"mod/{modality}/obs"])
            if "leiden" in mod_obs.columns:
                obs[f"{modality}:leiden"] = mod_obs["leiden"].reindex(obs.index)
    joint_column = {"refine": "leiden_refined", "wnn": "leiden_wnn", "concat_pca": "leiden_concat",
                    "mofa": "leiden_mofa"}[joint]  # fmt: skip
    short = {"rna": "rna:leiden", "protein": "protein:leiden", "joint": joint_column}
    columns = ([c for c in CLUSTERINGS if c in obs.columns] if wanted is None
               else [short.get(w, w) for w in wanted])  # fmt: skip
    found = {c: obs[c].astype("category") for c in columns if c in obs.columns}
    missing = [w for w in (wanted or []) if short.get(w, w) not in obs.columns]
    return found, missing


def run_proximity(config: Config) -> ProximityRun:
    """Count cells of each cluster and transcripts of each gene by distance to structures.

    Part A of the proximity analyses: densities by distance per sample,
    added up per donor and averaged over donors (:mod:`anzu.proximity`). Reads the masks,
    label images and cell distances of the structures step, the clusterings of
    ``anzu.h5mu`` (when the integrate step ran) and Xenium's ``transcripts.parquet``.
    Writes ``tables/proximity_curves.parquet``, ``tables/proximity_summary.csv``, the
    figures and ``results/proximity.json``.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    ProximityRun
        The tables and findings.
    """
    from anzu.io.xenium import read_gene_names, transcript_batches
    from anzu.plots.proximity import (
        figure_name as proximity_figure,
    )
    from anzu.plots.proximity import (
        plot_cluster_profiles,
        plot_gene_heatmap,
        plot_gene_profiles,
    )
    from anzu.proximity import (
        add_profiles,
        cluster_profiles,
        combine_donors,
        curve_table,
        fine_edges,
        relative_curves,
        summary_table,
        top_features,
        transcript_profiles,
        zero_donors_message,
    )
    from anzu.structure_qc import distance_field
    from anzu.structure_segmentation import read_labels
    from anzu.structures import MaskGrid, read_masks

    inputs = run_inspect(config, record=False)
    not_needed = _not_needed(config, "proximity")
    if not_needed is not None:
        return ProximityRun(inputs, findings=not_needed)
    kept = _keep_earlier(config, "proximity", inputs)
    if kept is not None:
        return ProximityRun(inputs, findings=kept)
    start = time.perf_counter()
    findings: list[Finding] = []
    settings_p = config.proximity
    out = Path(config.output_dir)
    tables = folder(out, "tables")
    fig_dir = folder(out, "figures")
    findings += remove_left_folders(out, "proximity")
    # From here on the results change, until record_step at the end.
    mark_unfinished(config, "proximity")
    for old in [*fig_dir.glob("proximity_*.png"), *fig_dir.glob("proximity_*.svg")]:
        old.unlink()  # figures of an earlier run (names or clusterings may have changed)

    def finish(curves: pd.DataFrame, summary: pd.DataFrame, figures: list) -> ProximityRun:
        if len(curves):
            curves.to_parquet(tables / "proximity_curves.parquet", index=False)
            summary.to_csv(tables / "proximity_summary.csv", index=False)
        else:
            for name in ("proximity_curves.parquet", "proximity_summary.csv"):
                (tables / name).unlink(missing_ok=True)
        write_json(folder(out, "results") / "proximity.json",
                   {"findings": [f.to_dict() for f in findings], "figures": figures,
                    "rows": rows, "settings": settings_p.model_dump(mode="json")})  # fmt: skip
        record_step(config, "proximity", time.perf_counter() - start, worst_level(findings))
        build_report(config.output_dir, config.project)
        return ProximityRun(inputs, curves, summary, findings)

    rows: list[dict] = []
    distance_file = tables / "structure_distances.parquet"
    if not distance_file.is_file():
        findings.append(Finding("fail", "proximity", "no cell distances: run anzu structures "
                                "first"))  # fmt: skip
        return finish(pd.DataFrame(), pd.DataFrame(), [])
    if not has_finished(out, "structures"):
        # Some samples or names may have no masks yet, or those of other settings.
        findings.append(Finding("fail", "proximity", "the structures step has not finished. "
                                f"{RUN_STRUCTURES}"))  # fmt: skip
        return finish(pd.DataFrame(), pd.DataFrame(), [])
    distances = pd.read_parquet(distance_file)
    try:
        clusters, missing = _clusterings(out / "anzu.h5mu", settings_p.clusterings,
                                         config.integration.joint)  # fmt: skip
    except DamagedFileError as err:
        mark_damaged(config, "integrate")  # the plan did not see it: see run_structures
        findings.append(Finding("fail", "proximity", f"{err}; anzu integrate makes it "
                                "again (the next anzu run does this)"))  # fmt: skip
        return finish(pd.DataFrame(), pd.DataFrame(), [])
    if not (out / "anzu.h5mu").is_file():
        findings.append(Finding("info", "proximity", "no clusters to count: anzu.h5mu does not "
                                "exist yet (run anzu integrate)"))  # fmt: skip
    elif missing:
        findings.append(Finding("warn", "proximity", "clusterings not in anzu.h5mu: "
                                + ", ".join(missing)))  # fmt: skip

    # Profiles per (structure name, group): one per sample.
    profiles: dict[tuple[str, str], list] = {}
    for sample, inp in zip(config.samples, inputs, strict=True):
        if not sample.structures or not inp.usable:
            continue
        frame = sources_for(sample, inp).frame
        has_transcripts = (settings_p.transcripts and sample.transcriptomics is not None
                           and (Path(sample.transcriptomics.path)
                                / "transcripts.parquet").is_file())  # fmt: skip
        if settings_p.transcripts and sample.has("rna") and not has_transcripts:
            findings.append(Finding("info", "proximity", "transcripts not counted: no "
                                    "transcripts.parquet", sample.id))  # fmt: skip
        genes = read_gene_names(Path(sample.transcriptomics.path)) if has_transcripts else []
        for entry in sample.structures:
            name = entry.name
            names = output_names(name, sample.id)
            try:
                # The user may have edited a mask: read the version the record points to.
                label_file = current_file(out, names["labels"])
                mask_file = current_file(out, names["masks"])
            except StructureFileError as err:
                findings.append(Finding("fail", "proximity", f"{name}: left out: {err}. "
                                        f"{RUN_STRUCTURES}", sample.id))  # fmt: skip
                continue
            if label_file is None or mask_file is None:
                findings.append(Finding("warn", "proximity", f"{name}: left out: no masks from "
                                        "the structures step", sample.id))  # fmt: skip
                continue
            labels, seg_um = read_labels(label_file)
            if not labels.any():
                findings.append(Finding("info", "proximity", f"{name}: left out: no kept "
                                        "structures", sample.id))  # fmt: skip
                continue
            masks, mask_um = read_masks(mask_file)
            seg_grid = MaskGrid(round(seg_um / frame.pixel_size_um), seg_um, labels.shape)
            m_grid = MaskGrid(round(mask_um / frame.pixel_size_um), mask_um,
                              masks["tissue"].shape)  # fmt: skip
            s = config.structures.for_name(name)
            upper = float(s.density_bands_um[-1]) + 4 * s.kde_bandwidth_um
            edges = fine_edges(upper)
            own = distances[(distances["sample_id"] == sample.id)
                            & (distances["structure"] == name)]  # fmt: skip
            with temporary_folder(out / "structures") as work:
                field_ = distance_field(labels, seg_grid, masks["stained_region"],
                                        masks["censor"], m_grid, upper, work)  # fmt: skip
                (area,) = field_.area_histograms(edges)
                for column, series in clusters.items():
                    p = cluster_profiles(name, column, sample.id, series, own, area, edges)
                    if p.total.sum():
                        profiles.setdefault((name, column), []).append(p)
                if genes:
                    batches = transcript_batches(Path(sample.transcriptomics.path), genes,
                                                 settings_p.min_qv)  # fmt: skip
                    p = transcript_profiles(name, sample.id, genes, batches, field_, area, edges)
                    profiles.setdefault((name, "transcripts"), []).append(p)
                    rows.append({"sample_id": sample.id, "structure": name,
                                 "transcripts": int(p.total.sum())})  # fmt: skip
            del labels, masks

    # Donors: add up their sections; then average the donors.
    donor_of = {s.id: s.donor_id for s in config.samples}
    curve_parts, summary_parts, figures = [], [], []
    from anzu.integrate import CLUSTERINGS

    for (name, group), parts in profiles.items():
        s = config.structures.for_name(name)
        bw, upper_table = s.kde_bandwidth_um, float(s.density_bands_um[-1])
        by_donor: dict[str, list] = {}
        for p in parts:
            by_donor.setdefault(donor_of[p.unit], []).append(p)
        pooled = any(len(v) > 1 for v in by_donor.values())
        donors = [relative_curves(add_profiles(v, d), bw, settings_p.min_expected)
                  for d, v in by_donor.items()]  # fmt: skip
        samples = ([relative_curves(p, bw, settings_p.min_expected) for p in parts]
                   if pooled else None)  # fmt: skip
        combined = combine_donors(donors)
        curve_parts.append(curve_table(combined, upper_table, with_samples=samples))
        summary = summary_table(combined, with_samples=samples)
        summary_parts.append(summary)
        if group == "transcripts":
            higher, lower = top_features(summary, settings_p.top_genes)
            kinds = ((plot_gene_heatmap, "genes_heatmap"), (plot_gene_profiles, "genes"))
            for plot, kind in kinds:
                if plot(combined, higher, lower, settings_p.figure_max_um, fig_dir) is not None:
                    figures.append((proximity_figure(name, kind), PROXIMITY_CAPTIONS[kind]))
        else:
            everyone = summary[summary["level"] == "all donors"].set_index("feature")["count"]
            title = CLUSTERINGS.get(group, group)
            plot_cluster_profiles(combined, title, settings_p.figure_max_um, fig_dir,
                                  everyone.to_dict())  # fmt: skip
            caption = f"{title}. {PROXIMITY_CAPTIONS['clusters']}"
            figures.append((proximity_figure(name, f"clusters_{group}"), caption))
        findings.append(Finding("info", "proximity", f"{name}, {group}: {len(parts)} samples "
                                f"of {len(by_donor)} donors"))  # fmt: skip
        zeros = zero_donors_message(summary)
        if zeros is not None:
            # info, like the line above: a result to read correctly, not a problem with the
            # input or the settings, for which this step uses warn and fail.
            findings.append(Finding("info", "proximity", zeros))
    if not profiles:
        findings.append(Finding("warn", "proximity", "nothing to count: no sample has kept "
                                "structures with clusters or transcripts"))  # fmt: skip
        return finish(pd.DataFrame(), pd.DataFrame(), [])
    curves = pd.concat(curve_parts, ignore_index=True)
    for column in ("structure", "group", "level", "unit", "feature"):
        curves[column] = curves[column].astype("category")
    return finish(curves, pd.concat(summary_parts, ignore_index=True), figures)
