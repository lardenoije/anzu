"""The inspect step: read every input's metadata and check that the inputs fit together.

No pixel data or cell data is loaded, so this takes seconds even for whole sections. It
answers: can anzu read the inputs, what are their pixel sizes, data types and channels, and
does the protein image line up with the Xenium image as configured. Structure images
are checked the same way: readable, with the configured channels, and placed on the
reference frame.

A sample without transcriptomics brings its cells as outlines in a file. These are read and
compared with the protein image's nuclear stain the first time, which takes longer, and kept
for the next time (:mod:`anzu.cell_input`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import tifffile

from anzu.cell_input import CellFileInfo, cell_findings, read_cells
from anzu.config import Config, SampleConfig, StructureInput
from anzu.findings import Finding
from anzu.geometry import scale_matrix
from anzu.io.protein import ProteinImageInfo, inspect_protein_image, strip_patterns
from anzu.io.xenium import XeniumInfo, inspect_xenium, read_protein_panel
from anzu.placement import PlacementResult, ReferenceGrid, check_placement
from anzu.structure_curation import outline_class, read_features, split_outlines


@dataclass
class StructureInputs:
    """Inspection result for one structure entry of one sample.

    Parameters
    ----------
    name
        Structure name.
    source
        ``"image"`` (a separate image), ``"protein"`` (a channel of the protein image),
        ``"polygons"`` or ``"mask"`` (ready-made outlines).
    image
        Metadata of the image the channel is read from (the protein image's for
        ``"protein"``), or None for outlines or when it could not be read.
    placement
        Placement of that image on the reference frame, or None.
    ok
        True when later steps can use the entry.
    """

    name: str
    source: str
    image: ProteinImageInfo | None = None
    placement: PlacementResult | None = None
    ok: bool = False


@dataclass
class SampleInputs:
    """Inspection result for one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    modalities
        Feature modalities configured for the sample (``"rna"``, ``"protein"``).
    xenium
        Xenium metadata, or None if it could not be read (or the sample has none).
    reference
        Size and pixel size of the reference image: the Xenium image, or the protein image
        for a sample without transcriptomics. None when it could not be read.
    cells
        What was read from the cell outline file of a sample without transcriptomics, or
        None (the cells then come from the Xenium folder, or could not be read).
    protein
        Protein image metadata, or None if it could not be read (or the sample has none).
    placement
        Placement check, or None if an input could not be read.
    structures
        Inspection of each structure entry, by name.
    findings
        All findings for this sample.
    """

    sample_id: str
    modalities: tuple[str, ...] = ("rna", "protein")
    xenium: XeniumInfo | None = None
    reference: ReferenceGrid | None = None
    cells: CellFileInfo | None = None
    protein: ProteinImageInfo | None = None
    placement: PlacementResult | None = None
    structures: dict[str, StructureInputs] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """True if later steps can process this sample.

        The source of the reference frame and the cells must be readable: the Xenium
        folder, or the protein image and the file with cell outlines, which must belong
        together. A configured protein image must be readable and placed on the frame.
        """
        if self.reference is None or (self.xenium is None and self.cells is None):
            return False
        if any(f.level == "fail" and f.check == "cells" for f in self.findings):
            return False
        if "protein" in self.modalities:
            return self.placement is not None and self.placement.ok
        return True


def inspect_sample(sample: SampleConfig, config: Config) -> SampleInputs:
    """Inspect the inputs of one sample.

    Parameters
    ----------
    sample
        The sample's configuration.
    config
        The whole configuration (for channel settings).

    Returns
    -------
    SampleInputs
        Metadata, placement and findings. Read errors become ``fail`` findings instead of
        stopping the run, so every sample is reported.
    """
    result = SampleInputs(sample.id, sample.modalities)

    def add(level: str, check: str, message: str) -> None:
        result.findings.append(Finding(level, check, message, sample.id))

    if sample.transcriptomics is not None:
        # The reference frame and the cells come from the Xenium folder.
        try:
            result.xenium = inspect_xenium(sample.transcriptomics.path)
            result.reference = ReferenceGrid("Xenium", tuple(result.xenium.image_shape),
                                             result.xenium.pixel_size_um)  # fmt: skip
            add("pass", "xenium", f"Xenium folder readable ({result.xenium.software_version})")
            for missing in result.xenium.missing_optional:
                add("info", "xenium", f"optional Xenium data not found: {missing}")
        except (OSError, ValueError) as err:
            add("fail", "xenium", str(err))

    if sample.protein is None:
        add("info", "protein", "no protein image: the protein steps leave this sample out")
    else:
        _inspect_protein(sample, config, result, add)
    for entry in sample.structures:
        result.structures[entry.name] = inspect_structure(sample, entry, config, result)
    return result


def _inspect_protein(
    sample: SampleConfig,
    config: Config,
    result: SampleInputs,
    add: Callable[[str, str, str], None],
) -> None:
    """Inspect the protein image of one sample and check its placement.

    Parameters
    ----------
    sample
        The sample's configuration (with a protein block).
    config
        The whole configuration (for channel settings).
    result
        The sample's inspection result, filled in place.
    add
        Adds a finding: ``add(level, check, message)``.
    """
    try:
        result.protein = inspect_protein_image(
            sample.protein.image,
            config.channels,
            channel_csv=sample.protein.channel_names,
            pixel_size_override_um=sample.protein.pixel_size_um,
        )
        add("pass", "protein", f"protein image readable ({result.protein.n_channels} channels)")
        for warning in result.protein.warnings:
            add("warn", "protein", warning)
        if sample.protein.nuclear_channel not in result.protein.channel_names:
            add(
                "fail",
                "protein",
                f"nuclear channel {sample.protein.nuclear_channel!r} not found; channels are "
                f"{result.protein.channel_names}. Set protein.nuclear_channel.",
            )
    except (OSError, ValueError) as err:
        add("fail", "protein", str(err))

    if sample.reference == "protein":
        if result.protein is not None:
            _inspect_own_frame(sample, config, result, add)
        return
    if result.xenium is not None and result.protein is not None:
        result.placement = check_placement(
            sample.id, result.reference, result.protein, sample.protein
        )
        result.findings += result.placement.findings
        result.protein.xenium_protein_channels = find_xenium_protein_channels(
            sample, result.xenium, result.protein, add, config.channels.clean_patterns
        )


def _inspect_own_frame(
    sample: SampleConfig,
    config: Config,
    result: SampleInputs,
    add: Callable[[str, str, str], None],
) -> None:
    """Make the protein image the reference frame, and read the cells drawn on it.

    Parameters
    ----------
    sample
        The sample's configuration, without transcriptomics.
    config
        The whole configuration (output folder and thresholds).
    result
        The sample's inspection result with the protein image's metadata, filled in place.
    add
        Adds a finding: ``add(level, check, message)``.
    """
    protein = result.protein
    if sample.protein.nuclear_channel not in protein.channel_names:
        return  # reported above; without it there is no nuclear stain on the frame
    if protein.pixel_size_um is None:
        add("fail", "protein", "the protein image has no pixel size, which anzu needs to measure "
            "in µm; set protein.pixel_size_um")  # fmt: skip
        return
    if sample.protein.xenium_protein == "on":
        add("warn", "protein", "protein.xenium_protein is 'on', but the sample has no Xenium "
            "folder with the list of its protein channels; no channel is treated as a Xenium "
            "Protein image")  # fmt: skip
    pixel_um = float(protein.pixel_size_um)
    result.reference = ReferenceGrid("protein", tuple(protein.shape[1:]), pixel_um)
    result.placement = PlacementResult("reference", scale_matrix(pixel_um), pixel_um, 1.0)
    add("info", "placement", "no transcriptomics: the protein image is the reference frame, and "
        "there is no registration to check")  # fmt: skip
    try:
        result.cells = read_cells(sample, protein, config.output_dir)
    except (OSError, ValueError) as err:
        add("fail", "cells", str(err))
        return
    result.findings += cell_findings(result.cells, sample, config.qc.ids)


def inspect_structure(
    sample: SampleConfig, entry: StructureInput, config: Config, result: SampleInputs
) -> StructureInputs:
    """Inspect one structure entry: its image, channels and placement, or its outlines.

    Findings are added to ``result.findings`` with the check ``"structures"`` and the
    structure name at the start of the message.

    Parameters
    ----------
    sample
        The sample's configuration.
    entry
        The structure entry.
    config
        The whole configuration (for channel cleaning).
    result
        The sample's inspection result so far (the reference and protein metadata are used).

    Returns
    -------
    StructureInputs
        Metadata, placement and whether the entry can be used.
    """
    out = StructureInputs(entry.name, entry.source)

    def add(level: str, message: str) -> None:
        result.findings.append(Finding(level, "structures", f"{entry.name}: {message}", sample.id))

    def on_reference_grid(path: Path, what: str) -> bool:
        """Check that a mask TIFF has the reference image's size (the reference grid)."""
        if result.reference is None:
            return True
        with tifffile.TiffFile(path) as tif:
            shape = tuple(tif.series[0].shape[-2:])
        height, width = result.reference.image_shape
        if shape != (height, width):
            add("fail", f"the {what} is {shape[1]} × {shape[0]} px but the "
                f"{result.reference.name} image is {width} × {height} px; a mask must be on the "
                "reference grid")  # fmt: skip
            return False
        return True

    # Optional files: a stained region replacing anzu's, and a curation file.
    for what, path in (("stained_region", entry.stained_region), ("curation", entry.curation)):
        if path is not None and not Path(path).is_file():
            add("fail", f"{what} file not found: {path}")
            return out
    if entry.stained_region is not None:
        region = Path(entry.stained_region)
        if region.suffix.lower() in (".tif", ".tiff") and not on_reference_grid(
            region, "stained_region mask"
        ):
            return out
        add("pass", f"stained region from {region.name} (replaces the one anzu finds)")
    if entry.curation is not None:
        add("pass", f"curation file: {Path(entry.curation).name}")

    if entry.source in ("polygons", "mask"):
        path = entry.polygons if entry.source == "polygons" else entry.mask
        if not Path(path).is_file():
            add("fail", f"{entry.source} file not found: {path}")
            return out
        if entry.source == "mask" and not on_reference_grid(Path(path), "mask"):
            return out
        add("pass", f"ready-made outlines ({entry.source}): {Path(path).name}")
        if entry.source == "polygons":
            # Units do not matter here: only the classes and the number of outlines.
            features = read_features(Path(path), "um")
            try:
                used = outline_class(features, entry.name)
            except ValueError as err:
                add("fail", str(err))
                return out
            n = len(split_outlines(features, entry.name)[0])
            if n == 0:
                add("warn", "the file holds no outlines of this structure")
            elif used != entry.name:
                outlines = "1 outline" if n == 1 else f"{n:,} outlines"
                add("info", f"{outlines} of class {used!r}, the file's only class, "
                    f"{'is' if n == 1 else 'are'} used")  # fmt: skip
        if entry.stain_source is None:
            out.ok = True
            return out
        # With a stain as well: the image is inspected below, for the stained region, the
        # censoring and the registration check.

    if entry.stain_source == "protein":
        # The channel comes from the protein image, which is inspected and placed above.
        out.image, out.placement = result.protein, result.placement
        if out.image is None:
            add("fail", "the protein image could not be read (see protein)")
            return out
        if entry.channel not in out.image.channel_names:
            add("fail", f"channel {entry.channel!r} not found in the protein image; channels "
                f"are {out.image.channel_names}")  # fmt: skip
            return out
        add("pass", f"channel {entry.channel} of the protein image")
        out.ok = out.placement is not None and out.placement.ok
        return out

    try:
        out.image = inspect_protein_image(
            entry.image,
            config.channels,
            channel_csv=entry.channel_names,
            pixel_size_override_um=entry.pixel_size_um,
            warn_unmatched=False,  # the channel settings are about the protein image
        )
    except (OSError, ValueError) as err:
        add("fail", str(err).replace("protein image", "structure image"))
        return out
    add("pass", f"structure image readable ({out.image.n_channels} channels)")
    for warning in out.image.warnings:
        add("warn", warning)
    missing = [c for c in (entry.channel, entry.nuclear_channel)
               if c is not None and c not in out.image.channel_names]  # fmt: skip
    if missing:
        add("fail", f"channel {', '.join(map(repr, missing))} not found in the structure image; "
            f"channels are {out.image.channel_names}")  # fmt: skip
        return out
    if result.reference is None:
        return out  # cannot place it without the reference (an earlier finding says why)
    out.placement = check_placement(
        sample.id, result.reference, out.image, entry, "structure image"
    )
    for f in out.placement.findings:
        add(f.level, f.message)
    out.ok = out.placement.ok
    return out


def find_xenium_protein_channels(
    sample: SampleConfig,
    xenium: XeniumInfo,
    protein: ProteinImageInfo,
    add: Callable[[str, str, str], None],
    clean_patterns: list[str],
) -> list[str]:
    """Find the protein image channels that are Xenium Protein images.

    Xenium Protein runs (Xenium Onboard Analysis 4.0 and later) store the protein channels in
    the morphology image, next to DAPI and the cell boundary stains. 10x subtracts an
    autofluorescence background from the protein channels only, adds an offset of 100 and
    sets pixels it could not correct (saturated autofluorescence) to 0. Later steps leave out
    those zeros and subtract the offset for the channels returned here. In other images, 0 is
    an ordinary intensity, so this is only done when the protein panel identifies the
    channels.

    Parameters
    ----------
    sample
        The sample's configuration (``protein.xenium_protein`` decides when to apply it).
    xenium
        Xenium folder metadata.
    protein
        Protein image metadata.
    add
        Adds a finding: ``add(level, check, message)``.
    clean_patterns
        Channel cleaning patterns (``channels.clean_patterns``), so that panel names match
        image names before renaming.

    Returns
    -------
    list of str
        Channel names (after cleaning and renaming), empty when none apply.
    """
    mode = sample.protein.xenium_protein
    if mode == "off":
        return []
    targets = read_protein_panel(xenium.path)
    if targets is None:
        if mode == "on":
            add("warn", "protein", "protein.xenium_protein is 'on', but the Xenium folder "
                "has no protein_panel.json; no channel is treated as a Xenium Protein "
                "image")  # fmt: skip
        return []
    inside = Path(protein.path).resolve().is_relative_to(Path(xenium.path).resolve())
    if mode == "auto" and not inside:
        add("info", "protein", "the Xenium folder has a protein panel, but the protein image "
            "is not in that folder, so its zeros and offset are left as they are. Set "
            "protein.xenium_protein: on if the image holds the Xenium Protein "
            "channels.")  # fmt: skip
        return []
    # Panel names match the image's channel names as 10x writes them; compare before
    # renaming, then return the names the rest of anzu uses.
    stripped = strip_patterns(protein.raw_channel_names, clean_patterns)
    found = [
        name
        for raw, plain, name in zip(
            protein.raw_channel_names, stripped, protein.channel_names, strict=True
        )
        if raw in targets or plain in targets
    ]
    if not found:
        add("warn", "protein", f"none of the protein panel's channels ({', '.join(targets)}) is "
            "in the protein image; no channel is treated as a Xenium Protein image")  # fmt: skip
        return []
    add("info", "protein", f"Xenium Protein channels ({', '.join(found)}): zero pixels "
        "(not corrected by 10x) are left out and 10x's offset of 100 is subtracted")  # fmt: skip
    return found


def inspect_inputs(config: Config) -> list[SampleInputs]:
    """Inspect the inputs of every sample.

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    list of SampleInputs
        One result per sample, in configuration order.
    """
    return [inspect_sample(sample, config) for sample in config.samples]


def inputs_summary(results: list[SampleInputs]) -> dict:
    """Turn inspection results into a JSON-ready summary for ``results/inputs.json``.

    Parameters
    ----------
    results
        Inspection results.

    Returns
    -------
    dict
        Per-sample metadata and all findings.
    """
    samples = []
    for r in results:
        entry: dict = {"sample_id": r.sample_id, "usable": r.usable,
                       "modalities": list(r.modalities)}  # fmt: skip
        if r.xenium is not None:
            x = r.xenium
            entry["xenium"] = {
                "path": x.path,
                "software_version": x.software_version,
                "resegmented": x.resegmented,
                "pixel_size_um": x.pixel_size_um,
                "n_cells": x.n_cells,
                "image_shape": x.image_shape,
                "image_dtype": x.image_dtype,
                "extent_um": x.extent_um,
            }
        if r.cells is not None:
            entry["cells"] = {**asdict(r.cells), "distance_um": r.cells.fit.distance_um}
        if r.protein is not None:
            p = r.protein
            entry["protein"] = {
                "path": p.path,
                "channels": p.channel_names,
                "raw_channels": p.raw_channel_names,
                "excluded": p.excluded,
                "dtype": p.dtype,
                "bit_depth": p.bit_depth,
                "shape": p.shape,
                "levels": len(p.level_shapes),
                "pixel_size_um": p.pixel_size_um,
                "pixel_size_source": p.pixel_size_source,
                "is_ome": p.is_ome,
                "is_tiled": p.is_tiled,
                "tile_shape": p.tile_shape,
                "compression": p.compression,
                "size_gb": round(p.size_gb, 2),
            }
        if r.placement is not None:
            pl = r.placement
            entry["placement"] = {
                "placement": pl.placement,
                "ok": pl.ok,
                "matrix": None if pl.matrix is None else pl.matrix.tolist(),
                "implied_pixel_size_um": pl.implied_pixel_size_um,
                "overlap_fraction": pl.overlap_fraction,
            }
        if r.structures:
            entry["structures"] = {
                name: {
                    "source": st.source,
                    "ok": st.ok,
                    "path": None if st.image is None else st.image.path,
                    "pixel_size_um": None if st.image is None else st.image.pixel_size_um,
                    "placement": None if st.placement is None else st.placement.placement,
                    "matrix": None
                    if st.placement is None or st.placement.matrix is None
                    else st.placement.matrix.tolist(),
                }
                for name, st in r.structures.items()
            }
        samples.append(entry)
    findings = [f.to_dict() for r in results for f in r.findings]
    return {"samples": samples, "findings": findings}
