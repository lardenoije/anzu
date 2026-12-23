"""Configuration: one YAML file per project, validated when it is loaded.

Only the inputs are required (project name, output folder, and per sample the
transcriptomics folder and, optionally, the protein image). Every other setting has a
default, and every threshold anzu uses is a setting here, never a constant in the code.
`anzu init` writes a template that lists every setting with its default and the
description given below, so the descriptions in this file are also the user-facing
documentation.

Relative paths in the YAML file are resolved against the folder that contains the file.
Unknown keys are rejected, so a typo such as `exlude:` is reported instead of silently ignored.
"""

from __future__ import annotations

import itertools
import os
import re
import types
import typing
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from anzu.ids import SAMPLE_ID_PATTERN


class ConfigError(ValueError):
    """Raised when a configuration file cannot be read or is invalid."""


def _resolve_path(value: Path, info: ValidationInfo) -> Path:
    """Resolve a relative path against the configuration file's folder.

    Parameters
    ----------
    value
        Path as written in the configuration.
    info
        Pydantic validation info; its context may hold ``base_dir``.

    Returns
    -------
    Path
        Absolute path (with ``~`` expanded) when a base folder is known, else unchanged.
    """
    value = value.expanduser()
    base = (info.context or {}).get("base_dir")
    if base is not None and not value.is_absolute():
        # normpath removes "../" without resolving symbolic links or mounted volumes.
        value = Path(os.path.normpath(Path(base) / value))
    return value


#: A path in the configuration; relative paths are resolved against the file's folder.
ConfigPath = Annotated[Path, AfterValidator(_resolve_path)]


class _Section(BaseModel):
    """Base class for configuration sections: unknown keys are errors."""

    model_config = ConfigDict(extra="forbid", validate_default=True)


# ---- Inputs per sample ------------------------------------------------------------------


class TranscriptomicsConfig(_Section):
    """Where the transcriptomics data of one sample is."""

    type: Literal["xenium"] = Field(
        "xenium", description="Platform of the transcriptomics data. Version 1 reads Xenium."
    )
    path: ConfigPath = Field(
        description="Xenium output folder (the folder that contains experiment.xenium)."
    )


class ProteinConfig(_Section):
    """Where the protein image of one sample is, and how it lines up with the reference."""

    type: Literal["image"] = Field(
        "image",
        description=(
            "Source of the protein data. image: a multichannel image (for example CODEX or "
            "COMET), measured per cell by anzu quantify. The only type so far."
        ),
    )
    image: ConfigPath = Field(description="Protein image, preferably a pyramidal OME-TIFF.")
    placement: Literal["reference_grid", "affine"] = Field(
        "reference_grid",
        description=(
            "reference_grid: the image is already registered and resampled onto the Xenium "
            "morphology image (same size and pixel size). affine: the original image plus "
            "a 3 x 3 affine matrix (see transform). Leave it at reference_grid for a sample "
            "without transcriptomics, whose protein image is itself the reference."
        ),
    )
    transform: ConfigPath | None = Field(
        None, description="CSV file with the 3 x 3 affine matrix (only for placement: affine)."
    )
    transform_format: Literal["um", "xenium_explorer"] = Field(
        "um",
        description=(
            "um: the matrix maps protein image pixels (x, y) to reference micrometers. "
            "xenium_explorer: the matrix maps protein image pixels to Xenium morphology "
            "image pixels, as in Xenium Explorer's image alignment file."
        ),
    )
    nuclear_channel: str = Field(
        "DAPI",
        description="Name of the nuclear stain channel (after cleaning), used for registration QC.",
    )
    channel_names: ConfigPath | None = Field(
        None,
        description=(
            "Optional CSV with columns index and name, for images whose metadata has no "
            "channel names, or to override them."
        ),
    )
    pixel_size_um: float | None = Field(
        None,
        gt=0,
        description=(
            "Pixel size in micrometers. Only for images whose metadata lacks it; anzu "
            "otherwise reads it from the image and warns if both are given and differ."
        ),
    )
    background_regions: ConfigPath | None = Field(
        None,
        description=(
            "Optional GeoJSON file with regions of background (no tissue), in micrometers "
            "of the reference frame. Used when protein.background is 'regions'."
        ),
    )
    xenium_protein: Literal["auto", "on", "off"] = Field(
        "auto",
        description=(
            "How to read the protein channels of a Xenium Protein run. 10x subtracts an "
            "autofluorescence background from these images, adds 100 so that negative "
            "values are kept, and sets pixels it could not correct to 0. For the channels "
            "listed in the Xenium folder's protein_panel.json, anzu then leaves out zero "
            "pixels and subtracts 100. auto: only when the protein image lies inside the "
            "Xenium output folder. on: also for a copy elsewhere. off: never."
        ),
    )

    @model_validator(mode="after")
    def _transform_matches_placement(self) -> ProteinConfig:
        """Require a transform for affine placement, and none for the reference grid."""
        if self.placement == "affine" and self.transform is None:
            raise ValueError("placement 'affine' needs a transform file")
        if self.placement == "reference_grid" and self.transform is not None:
            raise ValueError("a transform is only used with placement 'affine'")
        return self


#: Allowed structure names: they become parts of column names (``plaques_dist_um``).
STRUCTURE_NAME_PATTERN = r"[A-Za-z][A-Za-z0-9_]*"


class StructureInput(_Section):
    """One kind of structure on one sample, and where it comes from.

    Exactly one source per entry:

    - ``image`` and ``channel``: a channel of a separate registered image, placed on the
      reference frame as the protein image is (``placement``, ``transform``);
    - ``channel`` alone: a channel of the sample's protein image;
    - ``polygons`` or ``mask``: ready-made outlines, so anzu does not segment. With
      ``channel`` (and ``image``) as well, the stain still gives the stained region, the
      censoring and the registration check; without, all tissue counts as stained unless
      ``stained_region`` is given.

    ``stained_region`` replaces the stained region anzu finds; ``curation`` changes the
    role of single structures.
    """

    name: str = Field(
        description=(
            "Name of the structure, shared between samples (for example plaques). Letters, "
            "digits and underscores, starting with a letter: it becomes part of column names "
            "such as plaques_dist_um."
        )
    )
    image: ConfigPath | None = Field(
        None,
        description=(
            "Registered image with the structure's stain. Left out: the channel is read from "
            "the sample's protein image."
        ),
    )
    channel: str | None = Field(
        None,
        description=(
            "Name of the channel with the structure's stain (after cleaning and renaming, as "
            "for protein channels). With polygons or mask, the stain is used only for the "
            "stained region, the censoring and the registration check."
        ),
    )
    placement: Literal["reference_grid", "affine"] = Field(
        "reference_grid",
        description=(
            "How image lines up with the reference frame, as for the protein image: "
            "reference_grid (registered and resampled onto the Xenium morphology image) or "
            "affine (the original image plus a 3 x 3 matrix in transform)."
        ),
    )
    transform: ConfigPath | None = Field(
        None, description="CSV file with the 3 x 3 affine matrix (only for placement: affine)."
    )
    transform_format: Literal["um", "xenium_explorer"] = Field(
        "um", description="Format of the transform, as for the protein image."
    )
    nuclear_channel: str | None = Field(
        None,
        description=(
            "Name of a nuclear stain channel in image. When given, the registration check "
            "compares it with the reference DAPI, as for the protein image."
        ),
    )
    channel_names: ConfigPath | None = Field(
        None,
        description="Optional CSV with columns index and name, for an image without names.",
    )
    pixel_size_um: float | None = Field(
        None, gt=0, description="Pixel size in micrometers, only for an image without one."
    )
    polygons: ConfigPath | None = Field(
        None,
        description=(
            "Ready-made outlines: a GeoJSON file of polygons in micrometers of the reference "
            "frame. anzu then does not segment."
        ),
    )
    mask: ConfigPath | None = Field(
        None,
        description=(
            "Ready-made outlines as a label or binary mask TIFF on the reference grid (the "
            "Xenium morphology image's pixels). anzu then does not segment."
        ),
    )
    polygon_units: Literal["um", "reference_px"] = Field(
        "um",
        description=(
            "Units of the coordinates in polygons and in a GeoJSON stained_region: um (µm of "
            "the reference frame, as anzu writes them) or reference_px (pixels of the Xenium "
            "morphology image, as in anzu's file for editing and in QuPath's GeoJSON "
            "export)."
        ),
    )
    stained_region: ConfigPath | None = Field(
        None,
        description=(
            "Optional: the stained region (where the stain was acquired, and so where "
            "distances are measured), replacing the one anzu finds. A GeoJSON file of "
            "polygons (features of class 'stained region' when the file has classes, as in "
            "anzu's file for editing in structures/editing/), or a binary mask TIFF on the "
            "reference grid. Unstained tissue outside it censors distances as usual."
        ),
    )
    curation: ConfigPath | None = Field(
        None,
        description=(
            "Optional CSV that changes the role of single structures: columns structure_id, "
            "segmentation and action (keep, censor or remove). Start from the template anzu "
            "writes to structures/curation/: edit it there (anzu keeps a file you changed or "
            "configured) or copy it elsewhere. Refused when it was made for another "
            "segmentation, since structure IDs then differ."
        ),
    )

    @property
    def source(self) -> Literal["image", "protein", "polygons", "mask"]:
        """Where the structure comes from: a separate image, the protein image, or outlines."""
        if self.polygons is not None:
            return "polygons"
        if self.mask is not None:
            return "mask"
        return "image" if self.image is not None else "protein"

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        """Check the structure name against the allowed characters."""
        if not re.fullmatch(STRUCTURE_NAME_PATTERN, value):
            raise ValueError(
                f"structure name {value!r} may contain only letters, digits and '_' and must "
                "start with a letter"
            )
        return value

    @property
    def stain_source(self) -> Literal["image", "protein"] | None:
        """Where the stain comes from (a separate image or the protein image), or None."""
        if self.channel is None:
            return None
        return "image" if self.image is not None else "protein"

    @model_validator(mode="after")
    def _one_source(self) -> StructureInput:
        """Require exactly one source of outlines, and settings that fit it."""
        outlines = [f for f in ("polygons", "mask") if getattr(self, f) is not None]
        if len(outlines) > 1:
            raise ValueError("give polygons or mask, not both")
        if outlines and self.channel is None:
            used = [f for f in ("image", "transform", "nuclear_channel", "channel_names",
                                "pixel_size_um")
                    if getattr(self, f) is not None]  # fmt: skip
            if used:
                raise ValueError(
                    f"{outlines[0]} are ready-made outlines; {', '.join(used)} need the "
                    "channel with the stain (or leave them out)"
                )
            return self
        if self.channel is None:
            raise ValueError("give the channel with the structure's stain (or polygons or mask)")
        if self.image is None:
            used = [f for f in ("transform", "nuclear_channel", "channel_names", "pixel_size_um")
                    if getattr(self, f) is not None]  # fmt: skip
            if used or self.placement != "reference_grid":
                raise ValueError(
                    "without image the channel comes from the protein image, which has its own "
                    f"placement and settings; leave out {', '.join(used) or 'placement'}"
                )
            return self
        if self.placement == "affine" and self.transform is None:
            raise ValueError("placement 'affine' needs a transform file")
        if self.placement == "reference_grid" and self.transform is not None:
            raise ValueError("a transform is only used with placement 'affine'")
        return self


#: Modalities that give a table of cells by features, in the order anzu processes them.
#: Each is the name of a sample's configuration block and of a MuData modality (``rna``
#: for the ``transcriptomics`` block), so other platforms of the same kind keep the name.
FEATURE_MODALITIES: dict[str, str] = {"rna": "transcriptomics", "protein": "protein"}


class CellsConfig(_Section):
    """Ready-made cell outlines, for a sample without transcriptomics.

    One source: ``polygons`` (a GeoJSON file, as QuPath exports cells) or ``mask`` (a label
    image). The nuclei are optional: QuPath cells carry their own, and otherwise they can be
    given as a second file of the same kind. Each nucleus belongs to the cell it lies in.
    """

    polygons: ConfigPath | None = Field(
        None,
        description=(
            "GeoJSON file with one polygon per cell (.geojson, .json, .gz or .zip), for "
            "example exported from QuPath. QuPath cells bring their nucleus outline and "
            "their ID along."
        ),
    )
    nucleus_polygons: ConfigPath | None = Field(
        None,
        description=(
            "Optional second GeoJSON file with the nuclei, when polygons has only cell "
            "outlines. Each nucleus belongs to the cell it lies in."
        ),
    )
    units: Literal["image_px", "um"] = Field(
        "image_px",
        description=(
            "Units of the coordinates in the GeoJSON files: image_px (pixels of the protein "
            "image at full resolution, as QuPath exports them) or um (micrometers from the "
            "image's top left corner)."
        ),
    )
    mask: ConfigPath | None = Field(
        None,
        description=(
            "Instead of polygons: a label image (TIFF) of the protein image's size, 0 for "
            "background and a different whole number for each cell, which becomes its ID."
        ),
    )
    nucleus_mask: ConfigPath | None = Field(
        None,
        description=(
            "Optional second label image with the nuclei. Its numbers need not match those "
            "of mask: each nucleus belongs to the cell it lies in."
        ),
    )

    @property
    def paths(self) -> list[Path]:
        """The files that are set."""
        files = (self.polygons, self.nucleus_polygons, self.mask, self.nucleus_mask)
        return [f for f in files if f is not None]

    @model_validator(mode="after")
    def _one_source(self) -> CellsConfig:
        """Require polygons or a mask, with settings that fit."""
        if (self.polygons is None) == (self.mask is None):
            raise ValueError("give the cell outlines as polygons (GeoJSON) or as mask (label "
                             "image), one of the two")  # fmt: skip
        if self.polygons is None and self.nucleus_polygons is not None:
            raise ValueError("nucleus_polygons goes with polygons; use nucleus_mask with mask")
        if self.mask is None and self.nucleus_mask is not None:
            raise ValueError("nucleus_mask goes with mask; use nucleus_polygons with polygons")
        if self.mask is not None and self.units != "image_px":
            raise ValueError("units is about polygons; a mask is always on the image's pixels")
        return self


def _cells_kind(value: object) -> str:
    """Tell the two forms of ``cells`` apart: the word ``transcriptomics``, or a section.

    Parameters
    ----------
    value
        The value in the configuration.

    Returns
    -------
    str
        ``"outlines"`` for a section with files, otherwise ``"word"``. pydantic then checks
        the value against that form only, so its error messages are about the right one.
    """
    return "outlines" if isinstance(value, dict | CellsConfig) else "word"


#: Type of ``SampleConfig.cells``.
CellSource = Annotated[
    Annotated[Literal["transcriptomics"], Tag("word")] | Annotated[CellsConfig, Tag("outlines")],
    Discriminator(_cells_kind),
]


class SampleConfig(_Section):
    """One tissue section, with the modalities measured on it.

    Every modality is optional, but a sample needs at least one. The reference frame and the
    cells come from the transcriptomics dataset when there is one. Without it the protein
    image is the reference frame, and ``cells`` names the cell outlines. Samples of one run
    may have different modalities: steps for one modality use the samples that have it, and
    the combined steps (agreement, joint clustering) use the samples that have both.
    """

    id: str = Field(
        description=(
            "Short sample name, used in every cell key (sample_id:cell_id). Letters, digits, "
            "dots, dashes and underscores only."
        )
    )
    donor: str | None = Field(
        None,
        description=(
            "Optional donor (or animal) the section comes from. Analyses that compare "
            "samples, such as the proximity step, first combine the sections of one donor, "
            "so each donor counts once. Default: the sample ID (every section its own donor)."
        ),
    )
    transcriptomics: TranscriptomicsConfig | None = Field(
        None, description="The sample's transcriptomics dataset."
    )
    reference: Literal["transcriptomics", "protein"] | None = Field(
        None,
        description=(
            "Source of the reference frame: the coordinate system in micrometers that every "
            "other input is placed in. transcriptomics: the Xenium morphology image. "
            "protein: the protein image itself, for a sample without transcriptomics. "
            "Filled in from what the sample has, so it can be left out."
        ),
    )
    cells: CellSource | None = Field(
        None,
        description=(
            "Source of the cell outlines and cell IDs. transcriptomics: the Xenium "
            "segmentation (filled in when the sample has transcriptomics). A sample without "
            "transcriptomics needs cell outlines drawn on its protein image, for example in "
            "QuPath."
        ),
        json_schema_extra={"example": {"polygons": "/path/to/section_B_cells.geojson"}},
    )
    protein: ProteinConfig | None = Field(
        None,
        description=(
            "The sample's protein image. Optional: without it the protein steps leave this "
            "sample out."
        ),
    )
    labels: ConfigPath | None = Field(
        None, description="Optional CSV of external cell type labels (columns cell_id, label)."
    )
    structures: list[StructureInput] = Field(
        default_factory=list,
        description=(
            "Optional structures on this section, such as amyloid plaques, each with a name "
            "and one source: a channel of a registered image, a channel of the protein image, "
            "or ready-made outlines (see the example). Settings per structure name are in the "
            "top-level structures section."
        ),
        json_schema_extra={
            "example": {
                "name": "plaques",
                "image": "/path/to/section_A_abeta.ome.tif",
                "channel": "Abeta",
                "nuclear_channel": "DAPI",
            }
        },
    )

    @property
    def donor_id(self) -> str:
        """The donor this section counts as: ``donor`` when set, otherwise the sample ID."""
        return self.donor if self.donor is not None else self.id

    @property
    def layers(self) -> tuple[str, ...]:
        """Annotation layers this sample has (``"structures"``): outlines without features."""
        return ("structures",) if self.structures else ()

    @property
    def modalities(self) -> tuple[str, ...]:
        """Feature modalities this sample has (``"rna"``, ``"protein"``), in order."""
        return tuple(m for m, block in FEATURE_MODALITIES.items()
                     if getattr(self, block) is not None)  # fmt: skip

    def has(self, *modalities: str) -> bool:
        """Whether the sample has every one of the given modalities or annotation layers.

        Parameters
        ----------
        *modalities
            Modality or layer names, for example ``"rna"``, ``"protein"`` or
            ``"structures"``.

        Returns
        -------
        bool
            True when all are present.
        """
        return all(m in self.modalities or m in self.layers for m in modalities)

    @model_validator(mode="after")
    def _sources_present(self) -> SampleConfig:
        """Require at least one modality, and fill in where the frame and the cells come from."""
        if not self.modalities:
            raise ValueError("a sample needs at least one modality (transcriptomics or protein)")
        expected = "protein" if self.transcriptomics is None else "transcriptomics"
        if self.reference not in (None, expected):
            raise ValueError(
                "reference: protein is only for a sample without transcriptomics: the gene "
                "counts belong to the Xenium cells, in the Xenium image's coordinates"
                if expected == "transcriptomics"
                else "reference: transcriptomics needs a transcriptomics block"
            )
        self.reference = expected
        if expected == "transcriptomics":
            if isinstance(self.cells, CellsConfig):
                raise ValueError(
                    "cells: outlines are only for a sample without transcriptomics, because "
                    "the gene counts belong to the Xenium cells. To use another segmentation, "
                    "import it into the Xenium folder with Xenium Ranger (import-segmentation)"
                )
            self.cells = "transcriptomics"
        else:
            if not isinstance(self.cells, CellsConfig):
                raise ValueError(
                    "a sample without transcriptomics needs cell outlines: give cells: "
                    "{polygons: ...} (GeoJSON, for example from QuPath) or cells: {mask: ...} "
                    "(label image)"
                )
            if self.protein.placement != "reference_grid":
                raise ValueError(
                    "protein.placement: without transcriptomics the protein image is itself "
                    "the reference, so leave out placement and transform"
                )
        names = [s.name for s in self.structures]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"structure names appear more than once: {', '.join(duplicates)}")
        for entry in self.structures:
            if entry.source == "protein" and self.protein is None:
                raise ValueError(
                    f"structure {entry.name}: without image the channel comes from the protein "
                    "image, but this sample has none. Give image."
                )
        return self

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        """Check the sample ID against the allowed characters."""
        if not re.fullmatch(SAMPLE_ID_PATTERN, value):
            raise ValueError(
                f"sample id {value!r} may contain only letters, digits, '.', '-' and '_' "
                "and must start with a letter or digit"
            )
        return value


# ---- Settings ---------------------------------------------------------------------------


class ChannelsConfig(_Section):
    """How protein channel names are cleaned, renamed and excluded."""

    clean_patterns: list[str] = Field(
        default_factory=lambda: [r"\s+-\s+.*$"],
        description=(
            "Regular expressions removed from every channel name, in order. The default "
            "strips a fluorophore suffix such as ' - Opal 520 (Cy3)'."
        ),
    )
    rename: dict[str, str] = Field(
        default_factory=dict,
        description="Renames applied after cleaning, for example {Pan-Cytokeratin: PanCK}.",
    )
    exclude: list[str] = Field(
        default_factory=list,
        description="Channels (names after cleaning and renaming) left out of every analysis.",
    )
    analysis_compartment: dict[str, Literal["cell", "nucleus", "cytoplasm"]] = Field(
        default_factory=lambda: {"default": "cell"},
        description=(
            "Every compartment is always quantified. This chooses the one used for "
            "normalization and clustering: 'default' for all channels, plus per-channel "
            "overrides such as {Ki67: nucleus}."
        ),
    )

    @field_validator("clean_patterns")
    @classmethod
    def _valid_patterns(cls, value: list[str]) -> list[str]:
        """Check that every cleaning pattern is a valid regular expression."""
        for pattern in value:
            try:
                re.compile(pattern)
            except re.error as err:
                raise ValueError(f"invalid regular expression {pattern!r}: {err}") from err
        return value


class IdsQcConfig(_Section):
    """Thresholds for the cell identity and coordinate checks."""

    centroid_offset_warn_um: float = Field(
        0.5,
        ge=0,
        description=(
            "Warn when the median distance between the platform's centroids and anzu's "
            "polygon centroids exceeds this, in micrometers."
        ),
    )
    centroid_offset_fail_um: float = Field(
        2.0,
        ge=0,
        description="Fail when that median distance exceeds this, in micrometers.",
    )
    outside_image_warn_fraction: float = Field(
        0.01,
        ge=0,
        le=1,
        description=(
            "Warn when more than this fraction of cells lies partly or fully outside the "
            "protein image."
        ),
    )
    outline_fit_min_correlation: float = Field(
        0.1,
        ge=-1,
        le=1,
        description=(
            "For a sample whose cell outlines come from a file: the outlines must follow the "
            "nuclear stain at least this well (correlation between the stain and the drawn "
            "nuclei, or the cells' centers when there are no nuclei), otherwise the inputs "
            "count as not fitting together. -1 turns the check off."
        ),
    )
    outline_shift_warn_um: float = Field(
        1.5,
        ge=0,
        description=(
            "For the same samples: warn when the outlines would fit the nuclear stain better "
            "after moving them by more than this, in micrometers."
        ),
    )
    outline_shift_fail_um: float = Field(
        3.0, ge=0, description="Fail when that distance exceeds this, in micrometers."
    )


class RegistrationQcConfig(_Section):
    """Settings and thresholds for the registration check (Xenium DAPI against protein DAPI)."""

    tile_um: float = Field(
        100.0, gt=0, description="Side of the square tiles compared, in micrometers."
    )
    max_tiles: int = Field(
        400, ge=1, description="Maximum number of tiles per sample, spread over the tissue."
    )
    min_tissue_fraction: float = Field(
        0.5,
        ge=0,
        le=1,
        description="Only tiles at least this fraction covered by tissue are compared.",
    )
    smooth_um: float = Field(
        0.5,
        ge=0,
        description=(
            "Gaussian smoothing applied to both DAPI tiles before comparing, in micrometers "
            "(standard deviation). Evens out the different resolutions of the two images."
        ),
    )
    min_correlation: float = Field(
        0.3,
        ge=-1,
        le=1,
        description=(
            "A tile is reliable when the two DAPI tiles, after correcting the measured "
            "shift, correlate (Pearson) at least this much."
        ),
    )
    max_shift_um: float = Field(
        20.0,
        gt=0,
        description="Shifts larger than this are treated as failed measurements, in micrometers.",
    )
    warn_median_um: float = Field(
        1.0, ge=0, description="Warn when the median shift of reliable tiles exceeds this (µm)."
    )
    fail_median_um: float = Field(
        3.0, ge=0, description="Fail when the median shift of reliable tiles exceeds this (µm)."
    )
    warn_p90_um: float = Field(
        2.0,
        ge=0,
        description=(
            "Warn when the 90th percentile shift, or the largest displacement implied by "
            "leftover rotation or scaling, exceeds this (µm)."
        ),
    )
    min_reliable_fraction: float = Field(
        0.3,
        ge=0,
        le=1,
        description="Warn when fewer than this fraction of tiles give a reliable measurement.",
    )
    n_workers: int = Field(
        0, ge=0, description="Parallel workers for reading and comparing tiles (0: all cores)."
    )
    seed: int = Field(0, description="Random seed for choosing tiles, so runs are repeatable.")

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> RegistrationQcConfig:
        """Require the fail threshold to be at least the warn threshold."""
        if self.fail_median_um < self.warn_median_um:
            raise ValueError("fail_median_um must be at least warn_median_um")
        return self


class ChannelQcConfig(_Section):
    """Settings and thresholds for the protein channel checks."""

    overview_um: float = Field(
        2.0,
        gt=0,
        description=(
            "Channel maps, background and seams are measured on the coarsest pyramid level "
            "whose pixels are at most this size, in micrometers."
        ),
    )
    seam_block_um: float = Field(
        20.0,
        gt=0,
        description=(
            "Seams are looked for in a background map: the image divided into square blocks "
            "of this size (micrometers), each reduced to the mean (or a low percentile) of its "
            "pixels. Seams are found for acquisition tiles of up to about 70 blocks."
        ),
    )
    seam_block_percentile: float | None = Field(
        None,
        ge=0,
        le=100,
        description=(
            "Percentile of each block's pixels in the block map; empty for the block mean. "
            "The mean keeps the density of sparse pixels, which is how tiling shows in dim "
            "8-bit channels."
        ),
    )
    seam_window_um: float = Field(
        300.0,
        gt=0,
        description=(
            "Steps are averaged over windows of this length along each line, in "
            "micrometers. Shorter than an acquisition tile, longer than a cell."
        ),
    )
    tiling_ratio_warn: float = Field(
        0.17,
        ge=0,
        description=(
            "Flag a channel for suspected tiling when the steps at seams are larger than this "
            "fraction of the cell signal (99th percentile minus median of the cell means)."
        ),
    )
    low_signal_fraction_8bit: float = Field(
        0.004,
        ge=0,
        le=1,
        description=(
            "For 8-bit images: flag a channel as low-signal when the cell signal (99th "
            "percentile minus median of the cell means) is below this fraction of the data "
            "type's range (0.004 of 255 is about 1 intensity level). Also used for "
            "floating-point images, whose range is taken as the 99.9th percentile of their "
            "tissue pixels."
        ),
    )
    low_signal_fraction_16bit: float = Field(
        0.0001,
        ge=0,
        le=1,
        description=(
            "For 16-bit (and wider integer) images: as low_signal_fraction_8bit, against the "
            "data type's range (0.0001 of 65535 is about 7 intensity levels). Lower than the "
            "8-bit value because 16-bit images usually use only a small part of their range."
        ),
    )
    no_data_warn_fraction: float = Field(
        0.01,
        ge=0,
        le=1,
        description=(
            "Warn when more than this fraction of the tissue has no protein data (every "
            "channel exactly zero, as cropping or missing tiles leave behind)."
        ),
    )
    n_sample_tiles: int = Field(
        50,
        ge=1,
        description=(
            "Full-resolution tiles sampled over the tissue per sample, for the fraction of "
            "zero pixels, saturation and the number of intensity levels used."
        ),
    )
    sample_tile_px: int = Field(256, ge=16, description="Side of those tiles, in pixels.")
    seed: int = Field(0, description="Random seed for choosing the sampled tiles.")


class QcConfig(_Section):
    """Quality control (QC) thresholds."""

    ids: IdsQcConfig = Field(default_factory=IdsQcConfig)
    registration: RegistrationQcConfig = Field(default_factory=RegistrationQcConfig)
    channels: ChannelQcConfig = Field(default_factory=ChannelQcConfig)


class RnaFilterConfig(_Section):
    """Cell filters on the RNA data."""

    min_counts: int = Field(10, ge=0, description="Keep cells with at least this many gene counts.")
    min_genes: int = Field(
        3, ge=0, description="Keep cells with at least this many genes detected."
    )
    max_control_fraction: float | None = Field(
        None,
        ge=0,
        le=1,
        description=(
            "Optional: drop cells whose control probe and control codeword counts are more "
            "than this fraction of all their counts. Not applied when empty."
        ),
    )


class RnaNormalizationConfig(_Section):
    """How RNA counts are normalized before clustering."""

    size_factor: Literal["library_size", "area"] = Field(
        "library_size",
        description=(
            "library_size: divide each cell's counts by its total gene counts and multiply "
            "by target_sum (Marco Salas et al. 2025). area: divide by the cell's area "
            "relative to the median area instead, which keeps differences in total counts "
            "between cell types (Atta et al. 2024). Then log1p and scaling either way."
        ),
    )
    target_sum: float = Field(
        100.0, gt=0, description="Counts per cell after library-size normalization."
    )


class RnaConfig(_Section):
    """RNA settings."""

    filters: RnaFilterConfig = Field(default_factory=RnaFilterConfig)
    normalization: RnaNormalizationConfig = Field(default_factory=RnaNormalizationConfig)
    batch_correction: Literal["none", "harmony"] = Field(
        "none",
        description=(
            "Optional Harmony correction of the RNA principal components across sections, "
            "for example sections from different Xenium runs (needs the harmony extra: pip "
            "install anzu-spatial[harmony]). Set separately from protein.batch_correction."
        ),
    )


class ProteinFilterConfig(_Section):
    """Cell filters on the protein data, applied per sample."""

    top_intensity_percent: float = Field(
        1.0,
        ge=0,
        lt=100,
        description=(
            "Drop the brightest cells by total intensity (sum of the cell means over all "
            "channels except the nuclear channel and excluded channels), in percent per sample."
        ),
    )
    bottom_intensity_percent: float = Field(
        0.0, ge=0, lt=100, description="Drop the dimmest cells by total intensity, in percent."
    )
    sum_zscore_top_percent: float | None = Field(
        None,
        ge=0,
        lt=100,
        description=(
            "Optional: drop the cells with the highest sum of per-protein z-scores "
            "(each protein standardized across the cells of its sample), in percent. Catches "
            "cells that are bright in many channels at once. Not applied when empty."
        ),
    )


class MarkerPair(_Section):
    """A gene and the protein it encodes, measured in both modalities."""

    gene: str = Field(description="Gene name as in the transcriptomics panel, for example PTPRC.")
    protein: str = Field(description="Protein channel name (after cleaning), for example CD45.")


class ResolutionConfig(_Section):
    """Leiden resolution per clustering (higher gives more, smaller clusters)."""

    rna: float = Field(0.5, gt=0, description="Resolution of the RNA clustering.")
    protein: float = Field(0.5, gt=0, description="Resolution of the protein clustering.")
    joint: float = Field(0.5, gt=0, description="Resolution of the joint clusterings.")


class RefineConfig(_Section):
    """Settings for anchored refinement: cluster one modality, then split its clusters.

    The anchor modality defines the clusters. The other modality (the refining modality)
    may split an anchor cluster, but only when the split is clear, stable and seen in
    several samples, so noise or technical variation in the refining modality cannot
    reorganize the anchor clusters.
    """

    anchor: Literal["auto", "rna", "protein"] = Field(
        "auto",
        description=(
            "Modality that defines the clusters. auto takes the modality with more features "
            "(genes or channels) after exclusions, and RNA when they are equal. More "
            "features usually means more information, not more reliability, so set this "
            "explicitly when you know which modality is more reliable."
        ),
    )
    mode: Literal["clusters", "markers"] = Field(
        "clusters",
        description=(
            "How the refining modality splits an anchor cluster. clusters: Leiden clustering "
            "of the anchor cluster's cells on the refining modality's principal components. "
            "markers: high and low calls per feature (protein: see gating; genes: a "
            "minimum count), and a split by the most balanced marker. markers suits dim or "
            "noisy channels."
        ),
    )
    resolution: float = Field(
        0.3, gt=0, description="Leiden resolution within an anchor cluster (clusters mode)."
    )
    min_cells: int = Field(
        200, ge=10, description="Smallest subcluster, in cells; smaller ones are merged."
    )
    min_fraction: float = Field(
        0.05,
        gt=0,
        lt=0.5,
        description="Smallest subcluster as a fraction of its anchor cluster; smaller are merged.",
    )
    n_repeats: int = Field(
        5,
        ge=0,
        description=(
            "Subsamples used to test whether a split is stable (clusters mode; 0 skips the test)."
        ),
    )
    subsample: float = Field(
        0.8, gt=0, lt=1, description="Fraction of the anchor cluster's cells per subsample."
    )
    min_stability: float = Field(
        0.6,
        ge=0,
        le=1,
        description=(
            "Lowest mean adjusted Rand index (ARI) between the split of a subsample and the "
            "split of all cells for the split to count as stable."
        ),
    )
    min_samples: int = Field(
        2,
        ge=1,
        description=(
            "Every subcluster must appear in at least this many samples (capped at the "
            "number of samples that have the anchor cluster), so a split seen in one "
            "section only is rejected."
        ),
    )
    min_sample_share: float = Field(
        0.05,
        gt=0,
        lt=1,
        description=(
            "A subcluster appears in a sample when it holds at least this share of the "
            "anchor cluster's cells in that sample."
        ),
    )
    gating: Literal["reference", "mixture"] = Field(
        "reference",
        description=(
            "markers mode, protein channels: how a cell is called high or low, per sample. "
            "reference: high when brighter than reference_quantile of a negative reference "
            "(the anchor clusters with the lowest signal in that channel, or a control "
            "channel from controls); this needs no bimodal histogram and calls nothing "
            "when a channel has no signal above its reference. mixture: a two-component "
            "Gaussian mixture, used only where the channel is clearly bimodal "
            "(min_separation)."
        ),
    )
    reference_share: float = Field(
        0.2,
        gt=0,
        lt=1,
        description=(
            "gating: reference: the anchor clusters with the lowest mean in a channel, taken "
            "in order until they hold at least this share of a sample's cells, are that "
            "channel's negative reference in that sample."
        ),
    )
    reference_quantile: float = Field(
        0.99,
        gt=0.5,
        lt=1,
        description=(
            "gating: reference: a cell is high when brighter than this quantile of the "
            "reference, so about 1 - reference_quantile of reference cells are called high "
            "(the false-positive rate by construction)."
        ),
    )
    controls: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "gating: reference: channel to control channel, for example {CD45: CD20}. The "
            "control is imaged with the same dye and its target is (nearly) absent from the "
            "tissue, so it measures that dye's background and autofluorescence. It may be "
            "an excluded channel. Compared on raw intensities, so exposure differences "
            "between the two antibodies shift the threshold."
        ),
    )
    exclude_markers: list[str] = Field(
        default_factory=list,
        description=(
            "markers mode: features that may not split a cluster, for example "
            "[Fibronectin, Laminin]. They are still used for clustering and still gated "
            "(the gating table lists them). Useful for channels whose cell means reflect a "
            "cell's surroundings more than the cell itself, such as extracellular matrix."
        ),
    )
    min_positive: float = Field(
        0.1,
        gt=0,
        lt=0.5,
        description=(
            "markers mode: a marker can split an anchor cluster when between min_positive "
            "and 1 - min_positive of its cells are high (positive), in every sample counted. "
            "With reference gating, keep it well above 1 - reference_quantile."
        ),
    )
    min_separation: float = Field(
        2.0,
        gt=0,
        description=(
            "markers mode: smallest separation of the two mixture components of a protein "
            "channel (Ashman's D) for the channel to count as positive or negative in a "
            "sample."
        ),
    )
    rna_min_count: int = Field(
        1, ge=1, description="markers mode: a gene is positive in a cell from this many counts."
    )
    max_markers: int = Field(
        1,
        ge=1,
        le=3,
        description="markers mode: markers used per anchor cluster (up to 2^n subclusters).",
    )
    block_um: float = Field(
        500.0,
        gt=0,
        description=(
            "Spatial check: side of the square blocks (µm) over which each subcluster's "
            "spread is compared with its anchor cluster's spread."
        ),
    )
    flag_concentration: float = Field(
        0.4,
        ge=0,
        le=1,
        description=(
            "Spatial check: flag a subcluster as a suspected tiling artifact when its "
            "concentration (0: spread like its cluster, 1: in entirely different blocks of "
            "tissue; median over samples) reaches this value. Flagged subclusters are kept; "
            "confirm on their map."
        ),
    )


class ConcatConfig(_Section):
    """Settings for the concatenated PCA joint representation."""

    scaling: Literal["mfa", "total_variance"] = Field(
        "mfa",
        description=(
            "How each modality's principal components are scaled before they are put side "
            "by side. mfa divides each block by the standard deviation of its first "
            "component (multiple factor analysis), so a single dominant axis in one "
            "modality cannot outweigh the other. total_variance gives both blocks the same "
            "total variance."
        ),
    )
    protein_weight: float = Field(
        1.0,
        ge=0,
        description=(
            "Weight of the protein block after scaling (1: equal; below 1 trusts protein less)."
        ),
    )


class StabilityConfig(_Section):
    """Settings for the check of how much the clusters depend on the random seed.

    Leiden clustering visits the cells in a random order. When the data has clear groups,
    every order finds them; when it has not, each seed divides the cells differently.
    """

    n_repeats: int = Field(
        5,
        ge=0,
        description=(
            "How often each clustering is repeated with another random seed (0 skips the "
            "check). A repeat takes seconds to tens of seconds per clustering for hundreds "
            "of thousands of cells. The clusters themselves do not change."
        ),
    )
    min_ari: float = Field(
        0.75,
        ge=0,
        le=1,
        description=(
            "Warn when the mean adjusted Rand index (ARI; 1: identical) between a clustering "
            "and its repeats is below this value. In tests on synthetic data, cells without "
            "any groups gave 0.1 to 0.77, and clearly separate groups 0.85 to 1."
        ),
    )
    min_overlap: float = Field(
        0.75,
        ge=0,
        le=1,
        description=(
            "List a cluster as unstable when its mean overlap (Jaccard index: shared cells "
            "divided by all cells of the two clusters; 1: identical) with the most similar "
            "cluster of each repeat is below this value."
        ),
    )


class IntegrationConfig(_Section):
    """Settings for per-modality and joint clustering."""

    joint: Literal["refine", "wnn", "concat_pca", "mofa"] = Field(
        "refine",
        description=(
            "Main joint method: refine (cluster the anchor modality, then split clusters by "
            "the other modality only where the split is stable and seen in several samples; "
            "see refine), wnn (weighted nearest neighbors, Hao et al. 2021, through muon), "
            "concat_pca (both modalities' principal components side by side; see concat), "
            "or mofa (MOFA+; needs the mofa extra). Concatenated PCA is always computed as "
            "the baseline; WNN only when chosen here."
        ),
    )
    refine: RefineConfig = Field(default_factory=RefineConfig)
    concat: ConcatConfig = Field(default_factory=ConcatConfig)
    n_pcs_rna: int = Field(30, ge=2, description="Principal components of the RNA data.")
    n_pcs_protein: int = Field(
        15,
        ge=2,
        description="Principal components of the protein data (at most channels minus one).",
    )
    n_mofa_factors: int = Field(10, ge=2, description="Factors for MOFA+ (only for joint: mofa).")
    n_neighbors: int = Field(15, ge=2, description="Neighbors per cell in every neighbor graph.")
    n_multineighbors: int = Field(
        50,
        ge=5,
        description=(
            "Candidate neighbors per modality for the WNN graph. Lower uses less memory on "
            "large datasets (muon's default is 200)."
        ),
    )
    leiden_resolution: ResolutionConfig = Field(default_factory=ResolutionConfig)
    stability: StabilityConfig = Field(default_factory=StabilityConfig)
    umap: bool = Field(
        True, description="Compute UMAP embeddings for the figures (several minutes per graph)."
    )
    seed: int = Field(0, description="Random seed for PCA, neighbors, Leiden and UMAP.")


class LabelMarker(_Section):
    """A cell type label and a protein expected to be high in cells with that label."""

    label: str = Field(description="Cell type label as written in the labels files.")
    protein: str = Field(description="Protein channel name (after cleaning).")


class AgreementConfig(_Section):
    """Settings for the agreement between RNA and protein of the same marker."""

    n_bootstrap: int = Field(
        200,
        ge=0,
        description=(
            "Bootstrap resamples of the cells for the confidence interval of the fold "
            "enrichment (0: no interval)."
        ),
    )
    confidence: float = Field(
        0.95, gt=0, lt=1, description="Confidence level of the bootstrap interval."
    )
    min_qv: float = Field(
        20.0,
        ge=0,
        description=(
            "Transcripts with a lower quality value are left out of the nuclear and "
            "cytoplasmic RNA counts (Xenium uses 20 for its own count matrix)."
        ),
    )
    min_rna_positive: int = Field(
        20,
        ge=1,
        description=(
            "Fewest RNA-positive cells needed to report an enrichment for a pair in a sample."
        ),
    )
    label_markers: list[LabelMarker] = Field(
        default_factory=list,
        description=(
            "Optional: cell type labels (from each sample's labels file) and a protein that "
            "marks them, listed as {label: Microglia, protein: CD68}. anzu then reports how "
            "strongly cells with the label are enriched among the top cells for that protein."
        ),
    )
    seed: int = Field(0, description="Random seed for the bootstrap.")


class ProteinSettingsConfig(_Section):
    """Protein settings that apply to all samples."""

    background: Literal["off_tissue", "tissue_percentile", "regions"] = Field(
        "off_tissue",
        description=(
            "How the background per channel is estimated: off_tissue (median of pixels "
            "outside the tissue), tissue_percentile (a low percentile of tissue pixels), or "
            "regions (median inside each sample's protein.background_regions)."
        ),
    )
    background_percentile: float = Field(
        5.0, ge=0, le=100, description="Percentile used by background: tissue_percentile."
    )
    transform: Literal["arcsinh", "none"] = Field(
        "arcsinh",
        description=(
            "After background subtraction: arcsinh(x / cofactor), then z-score per section "
            "(Hunter et al. 2024); or none for z-score only (Hickey et al. 2021)."
        ),
    )
    arcsinh_cofactor: Literal["auto"] | float = Field(
        "auto",
        description=(
            "Cofactor of the arcsinh transform: a number for every channel, or auto to set "
            "it per channel and section to five times the background spread, at least one "
            "intensity step for integer images. The automatic value is a heuristic of "
            "anzu's, not a published method; the report lists the values used."
        ),
    )
    batch_correction: Literal["none", "harmony"] = Field(
        "none",
        description=(
            "Optional Harmony correction of the protein principal components across sections "
            "(needs the harmony extra: pip install anzu-spatial[harmony]). Set separately "
            "from rna.batch_correction."
        ),
    )
    filters: ProteinFilterConfig = Field(default_factory=ProteinFilterConfig)

    @field_validator("arcsinh_cofactor")
    @classmethod
    def _positive_cofactor(cls, value: str | float) -> str | float:
        """Require a positive number when the cofactor is fixed."""
        if value != "auto" and float(value) <= 0:
            raise ValueError("arcsinh_cofactor must be auto or a positive number")
        return value


class QuantifyConfig(_Section):
    """Settings for measuring protein intensities per cell, nucleus and cytoplasm."""

    tile_um: float = Field(
        500.0,
        gt=0,
        description=(
            "Side of the square tiles the protein image is processed in, in micrometers. "
            "Results do not depend on it; larger tiles use more memory per worker."
        ),
    )
    median: bool = Field(
        False,
        description=(
            "Also compute the median per cell and compartment. Needs sorting every pixel "
            "value, which makes the step several times slower."
        ),
    )
    saturated_warn_fraction: float = Field(
        0.01,
        ge=0,
        le=1,
        description=(
            "Warn when more than this fraction of the pixels inside cells is saturated "
            "(at the largest value of the data type) in a channel."
        ),
    )
    dapi_correlation_warn: float = Field(
        0.5,
        ge=-1,
        le=1,
        description=(
            "Warn when the median per-cell correlation (Pearson) between the Xenium DAPI "
            "and the protein DAPI inside each cell is below this."
        ),
    )
    n_workers: int = Field(
        0, ge=0, description="Parallel worker processes for the tiles (0: all cores)."
    )


# ---- Exports ----------------------------------------------------------------------------


class ExportConfig(_Section):
    """Exports to other tools: a Seurat object for R and a SpatialData store for Python."""

    formats: list[Literal["seurat", "spatialdata"]] = Field(
        default_factory=list,
        description=(
            "Exports that anzu run writes after integrate, for example [seurat, spatialdata]. "
            "anzu export writes either one on request, whatever is listed here."
        ),
    )
    images: Literal["none", "lowres", "copy"] = Field(
        "none",
        description=(
            "Images in the SpatialData export: none (tables and outlines only, small and "
            "fast), lowres (the Xenium DAPI and every protein channel at about image_um per "
            "pixel, from the images' own pyramid levels) or copy (full resolution; tens of "
            "gigabytes for a whole slide). The documentation shows how to add the "
            "full-resolution images to an export after loading it."
        ),
    )
    image_um: float = Field(
        4.0,
        gt=0,
        description=(
            "Pixel size wanted for images: lowres, in µm. anzu uses the pyramid level closest "
            "to it, so the actual pixel size can differ (it is recorded in the export)."
        ),
    )
    rscript: str = Field(
        "Rscript",
        description=(
            "Command that runs R scripts, for the Seurat export. If it is not found, anzu "
            "writes the inputs and prints the command to run in R."
        ),
    )


# ---- Figures ----------------------------------------------------------------------------


class TissueConfig(_Section):
    """The tissue mask, from the reference DAPI image.

    Used for structures and by the protein channel checks.
    """

    pixel_um: float = Field(
        1.7,
        gt=0,
        description=(
            "Pixel size of the tissue and region masks, in micrometers (rounded to a whole "
            "number of reference pixels). Coarse is enough for tissue and fast."
        ),
    )
    smooth_um: float = Field(
        5.0, ge=0, description="Gaussian smoothing (sigma, µm) of the DAPI before thresholding."
    )
    close_um: float = Field(
        25.0,
        ge=0,
        description=(
            "Radius (µm) of the closing that joins tissue between nuclei: gaps up to twice "
            "this wide count as tissue. Human cortex and white matter have nuclei far enough "
            "apart that 10 µm leaves the mask full of holes. Raise it when anzu warns that "
            "little or sparse tissue was found."
        ),
    )
    keep_holes_below_um2: float = Field(
        20_000.0,
        ge=0,
        description=(
            "Holes in the tissue smaller than this (µm²) count as tissue (vessel lumens, "
            "cracks); larger holes (ventricles, tears) do not."
        ),
    )
    min_area_um2: float = Field(
        50_000.0,
        ge=0,
        description=(
            "Pieces of tissue smaller than this (µm²) are left out (when all are smaller, the "
            "largest is kept)."
        ),
    )
    min_cell_area_covered: float = Field(
        0.9,
        ge=0,
        le=1,
        description=(
            "Warn when the tissue found covers less than this fraction of the area where "
            "cells lie: tissue is then taken for background, usually because the nuclear "
            "stain is dim or uneven. The warning suggests a value for close_um."
        ),
    )


#: Flags an object can get, in the order they are checked and listed: the four filters, then
#: vessel-like (holes in more than ``vessel_hole_fraction`` of the filled area).
STRUCTURE_FLAGS: tuple[str, ...] = (
    "below_min_area", "tissue_edge", "too_large", "elongated", "vessel_like",
)  # fmt: skip

StructureFlag = Literal["below_min_area", "tissue_edge", "too_large", "elongated", "vessel_like"]
FlagAction = Literal["keep", "censor", "remove"]

#: Default action per flag (``flag_actions``). The defaults act only on what is likely a
#: technical artifact in any stain: specks just above the threshold are removed, and objects
#: at the tissue edge (edge staining, cut structures) censor. Size and shape say nothing
#: about quality on their own (a vessel stain is full of long, large and hollow objects), so
#: those flags are only recorded, and it is up to the user to act on them for their stain.
DEFAULT_FLAG_ACTIONS: dict[str, str] = {
    "below_min_area": "remove",
    "tissue_edge": "censor",
    "too_large": "keep",
    "elongated": "keep",
    "vessel_like": "keep",
}


class StructureSettings(_Section):
    """Settings for one structure name (structures)."""

    stained_smooth_um: float = Field(
        10.0,
        ge=0,
        description=(
            "Gaussian smoothing (sigma, µm) of the structure channel before finding the "
            "stained region: the tissue where the channel was acquired."
        ),
    )
    unstained_max_level: float = Field(
        0.3,
        gt=0,
        le=1,
        description=(
            "An Otsu threshold on the tissue splits it into a dim and a bright side. The dim "
            "side counts as unstained (not acquired) only when its median lies below this "
            "fraction of the way from the background off the tissue (0) to the bright side "
            "(1): tissue where the stain was not acquired looks like the slide. Otherwise "
            "the threshold only splits acquired tissue, and all tissue counts as stained."
        ),
    )
    min_stained_fraction: float = Field(
        0.1,
        ge=0,
        le=1,
        description=(
            "The bright side must also cover at least this fraction of the tissue to count "
            "as the stained region. A smaller bright side is a bright part of a section that "
            "was stained everywhere (such as an edge or a fold), so all tissue counts as "
            "stained, with a warning. When a smaller part really was stained, give "
            "stained_region, or lower this."
        ),
    )
    edge_level: float = Field(
        0.5,
        gt=0,
        lt=1,
        description=(
            "Where the stained region ends: the smoothed intensity at this fraction of the "
            "way from the background to the stained tissue. 0.5 puts the edge at the true "
            "boundary; larger values move it into the stained tissue, so more cells near the "
            "boundary are censored."
        ),
    )
    background_distance_um: float = Field(
        50.0,
        gt=0,
        description=(
            "The background is the median of the structure channel at least this far from "
            "the tissue (pixels without data left out; 0 when there are none)."
        ),
    )
    unstained_opening_um: float = Field(
        10.0,
        ge=0,
        description=(
            "Radius (µm) of the opening applied to unstained tissue before it is used to "
            "censor distances; removes thin slivers along the tissue edge."
        ),
    )
    min_unstained_um2: float = Field(
        50_000.0,
        ge=0,
        description="Pieces of unstained tissue smaller than this (µm²) are not used to censor.",
    )
    warn_unstained_fraction: float = Field(
        0.05,
        ge=0,
        le=1,
        description="Warn when unstained tissue is more than this fraction of the tissue.",
    )
    # Segmentation (stage 2), in the stained region.
    seg_um: float = Field(
        0.85,
        gt=0,
        description=(
            "Pixel size (µm) at which structures are segmented: a whole number of reference "
            "pixels close to this (4 Xenium pixels for 0.85)."
        ),
    )
    background_um: float = Field(
        100.0,
        ge=0,
        description=(
            "Width (µm) of the median filter that estimates the slowly changing tissue "
            "background, which is subtracted before thresholding. It must be more than twice "
            "the width of the widest solid structure: the inside of a wider one counts as "
            "background and is lost (with 100, from about 50 µm wide). Walls around a lumen "
            "are narrow, so large vessels are fine. 0 for no correction."
        ),
    )
    background_pixel_um: float = Field(
        6.8,
        gt=0,
        description="Pixel size (µm) at which the background is estimated.",
    )
    smooth_um: float = Field(
        1.0, ge=0, description="Gaussian smoothing (sigma, µm) before thresholding."
    )
    threshold: Literal["triangle", "otsu", "mad"] | float = Field(
        "triangle",
        description=(
            "Threshold on the background-corrected, smoothed channel, set per sample on its "
            "stained tissue: triangle, otsu, mad (the median plus mad_k times the MAD), or a "
            "number, which keeps structures comparable between samples."
        ),
    )
    mad_k: float = Field(
        5.0, gt=0, description="k of the threshold rule mad (median plus k times the MAD)."
    )
    close_um: float = Field(
        2.0,
        ge=0,
        description="Radius (µm) of the closing that joins fragments of one structure.",
    )
    hole_fill_um2: float = Field(
        50.0,
        ge=0,
        description=(
            "Holes in a structure smaller than this (µm²) are filled; larger ones, such as "
            "vessel lumens, stay open."
        ),
    )
    min_area_um2: float = Field(
        50.0, ge=0, description="Objects smaller than this (µm²) are flagged below_min_area."
    )
    max_area_um2: float = Field(
        2000.0,
        gt=0,
        description=(
            "Objects larger than this (µm²) are flagged too_large. Kept by default; set the "
            "flag's action when the structures of interest are smaller (flag_actions)."
        ),
    )
    edge_margin_um: float = Field(
        5.0,
        ge=0,
        description=(
            "Objects with any pixel within this distance (µm) of the tissue edge are flagged "
            "tissue_edge (the tissue's edge, not the stained region's)."
        ),
    )
    max_axis_ratio: float = Field(
        4.0,
        gt=1,
        description=(
            "Objects whose major-to-minor axis ratio is above this are flagged elongated "
            "(for example folds, fibers, vessels cut lengthwise). Kept by default."
        ),
    )
    vessel_hole_fraction: float = Field(
        0.2,
        gt=0,
        le=1,
        description=(
            "Objects whose holes make up more than this fraction of their filled area are "
            "flagged vessel_like (ring-shaped). Kept by default."
        ),
    )
    flag_actions: dict[StructureFlag, FlagAction] = Field(
        default_factory=lambda: dict(DEFAULT_FLAG_ACTIONS),
        description=(
            "What happens to objects with each flag: keep (a structure, the flag stays in the "
            "tables for filtering later), censor (not a structure, but cells closer to it "
            "than to the nearest structure are censored, since it may be one, such as a "
            "structure cut by the tissue edge) or remove (as if it were not there; nearby "
            "cells get the distance to the next structure). An object with several flags "
            "takes the strictest action (remove, then censor, then keep). Flags left out "
            "keep their default, which suits any stain: below_min_area remove (many, and "
            "mostly specks just above the threshold), tissue_edge censor (edge staining), "
            "and too_large, elongated and vessel_like keep (size and shape depend on what "
            "was stained)."
        ),
    )
    note: str | None = Field(
        None,
        description=(
            "Free text shown in the report with this structure name, for example why the "
            "filters and flag actions are set as they are."
        ),
    )

    @field_validator("flag_actions", mode="before")
    @classmethod
    def _merge_flag_actions(cls, value: object) -> object:
        """Fill in the default action of flags the configuration leaves out.

        Parameters
        ----------
        value
            The configured mapping (flag to action), or None.

        Returns
        -------
        object
            The defaults updated with the configured mapping.
        """
        if value is None:
            return dict(DEFAULT_FLAG_ACTIONS)
        if isinstance(value, dict):
            return {**DEFAULT_FLAG_ACTIONS, **value}
        return value

    distance_check_um: float = Field(
        100.0,
        gt=0,
        description=(
            "The raster check of the cell distances (a distance map of the structure label "
            "image) compares distances up to this many µm with the polygon distances."
        ),
    )
    density_bands_um: list[float] = Field(
        default_factory=lambda: [float(x) for x in [*range(0, 200, 10), *range(200, 525, 25)]],
        min_length=2,
        description=(
            "Edges (µm) of the distance bands for the cell density by distance: cells per mm² "
            "of stained tissue in each band. Distances beyond the last edge form one more "
            "band, and cells inside a structure another. With a first edge above 0, the cells "
            "and the tissue at a distance above 0 and below that edge are left out of the bands "
            "and of the overall density that relative densities refer to; a warning gives the "
            "number of cells. Default: 10 µm bands to 200 µm, then 25 µm bands to 500 µm."
        ),
    )
    kde_bandwidth_um: float = Field(
        5.0,
        gt=0,
        description=(
            "Bandwidth (µm, the Gaussian's sigma) of the kernel density estimates of the "
            "cell distances and of the cell density by distance."
        ),
    )
    warn_min_structures: int = Field(
        10,
        ge=0,
        description="Warn when a sample keeps fewer structures of this name than this.",
    )

    @field_validator("density_bands_um")
    @classmethod
    def _bands_increase(cls, value: list[float]) -> list[float]:
        """Check that the band edges start at 0 or more and increase."""
        if value[0] < 0 or any(b <= a for a, b in itertools.pairwise(value)):
            raise ValueError("density_bands_um must start at 0 or more and increase")
        return value


class StructuresConfig(_Section):
    """Settings for structures."""

    tissue: TissueConfig = Field(default_factory=TissueConfig)
    settings: dict[str, StructureSettings] = Field(
        default_factory=dict,
        description=(
            "Settings per structure name, for example plaques. Names without an entry use "
            "the defaults shown in the example."
        ),
        json_schema_extra={"example": {"plaques": {}}},
    )

    def for_name(self, name: str) -> StructureSettings:
        """Return the settings of one structure name (the defaults when it has no entry).

        Parameters
        ----------
        name
            Structure name.

        Returns
        -------
        StructureSettings
            The settings.
        """
        return self.settings.get(name, StructureSettings())

    @field_validator("settings")
    @classmethod
    def _valid_names(cls, value: dict[str, StructureSettings]) -> dict[str, StructureSettings]:
        """Check the structure names used as keys."""
        for name in value:
            if not re.fullmatch(STRUCTURE_NAME_PATTERN, name):
                raise ValueError(
                    f"structure name {name!r} may contain only letters, digits and '_'"
                )
        return value


class ProximityConfig(_Section):
    """Settings for the proximity step: how cells and transcripts change with distance."""

    clusterings: list[str] | None = Field(
        None,
        description=(
            "Clusterings whose clusters are counted by distance: rna, protein, joint (the "
            "main joint clustering), or a column of the cell table of anzu.h5mu such as "
            "leiden_concat. Default: every clustering in anzu.h5mu."
        ),
    )
    transcripts: bool = Field(
        True,
        description=(
            "Count every transcript by its distance to the nearest structure, from the Xenium "
            "transcripts.parquet. This needs no cell segmentation. Samples without the file "
            "are left out of this part."
        ),
    )
    min_qv: float = Field(
        20.0,
        ge=0,
        description="Lowest transcript quality value counted (Xenium's count matrix uses 20).",
    )
    min_expected: float = Field(
        50.0,
        gt=0,
        description=(
            "A density curve is shown only where the tissue under the kernel would hold at "
            "least this many cells or transcripts of the cluster or gene at its density over "
            "the whole region. With 50 the Poisson noise is about 14% (1 / sqrt(50))."
        ),
    )
    figure_max_um: float = Field(
        200.0,
        gt=0,
        description=(
            "Largest distance (µm) shown in the figures. The tables go as far as the "
            "structures' density_bands_um."
        ),
    )
    top_genes: int = Field(
        12,
        ge=1,
        description=(
            "Genes shown in the figures in each direction (higher and lower near the "
            "structures), ranked on all donors together."
        ),
    )


class FiguresConfig(_Section):
    """Figures in the report and those written by anzu overlay."""

    scale_bar: bool = Field(
        True,
        description=(
            "Draw a scale bar on every figure in tissue coordinates (maps of cells, images "
            "and image tiles). Its length is a round number of µm that fits the panel. Changing "
            "it does not rerun any step; it applies to the figures of steps that run next "
            "(anzu run --from qc-registration redraws all of them)."
        ),
    )


# ---- Whole file -------------------------------------------------------------------------


class Config(_Section):
    """A whole anzu configuration file."""

    project: str = Field(description="Project name, shown in the report.")
    output_dir: ConfigPath = Field(
        description="Folder for all outputs. Must be outside the anzu source repository."
    )
    samples: list[SampleConfig] = Field(min_length=1, description="The tissue sections.")
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    qc: QcConfig = Field(default_factory=QcConfig)
    quantify: QuantifyConfig = Field(default_factory=QuantifyConfig)
    rna: RnaConfig = Field(default_factory=RnaConfig)
    protein: ProteinSettingsConfig = Field(default_factory=ProteinSettingsConfig)
    marker_pairs: list[MarkerPair] = Field(
        default_factory=list,
        description=(
            "Genes and proteins measured in both modalities, compared by anzu agreement. "
            "List each as {gene: PTPRC, protein: CD45}."
        ),
    )
    agreement: AgreementConfig = Field(default_factory=AgreementConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    structures: StructuresConfig = Field(default_factory=StructuresConfig)
    proximity: ProximityConfig = Field(default_factory=ProximityConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    figures: FiguresConfig = Field(default_factory=FiguresConfig)

    @field_validator("samples")
    @classmethod
    def _unique_sample_ids(cls, value: list[SampleConfig]) -> list[SampleConfig]:
        """Reject duplicate sample IDs, which would make cell keys ambiguous."""
        ids = [s.id for s in value]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate sample ids: {', '.join(duplicates)}")
        return value

    @field_validator("output_dir")
    @classmethod
    def _outside_source_tree(cls, value: Path) -> Path:
        """Refuse an output folder inside the anzu source repository (data protection)."""
        root = source_repository_root()
        if root is not None and value.resolve().is_relative_to(root):
            raise ValueError(
                f"output_dir {value} is inside the anzu source repository {root}; "
                "outputs must be written elsewhere so they can never be committed"
            )
        return value


def source_repository_root() -> Path | None:
    """Find the anzu source repository, when anzu is installed from a source checkout.

    Returns
    -------
    Path or None
        The folder with anzu's ``pyproject.toml``, or None for a normal installation.
    """
    package_dir = Path(__file__).resolve().parent
    for parent in package_dir.parents:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file() and 'name = "anzu-spatial"' in pyproject.read_text("utf-8"):
            return parent
    return None


def _format_validation_error(err: ValidationError) -> str:
    """Turn a pydantic validation error into short, readable lines.

    Parameters
    ----------
    err
        The validation error.

    Returns
    -------
    str
        One line per problem, such as ``samples.0.protein.placement: Input should be ...``.
    """
    lines = []
    for e in err.errors():
        # "word" and "outlines" are anzu's names for the two forms of cells, not settings.
        parts = [str(part) for part in e["loc"]]
        parts = [p for i, p in enumerate(parts)
                 if not (i and parts[i - 1] == "cells" and p in ("word", "outlines"))]  # fmt: skip
        location = ".".join(parts) or "(top level)"
        message = e["msg"].removeprefix("Value error, ")
        if e["type"] == "extra_forbidden":
            message = "unknown setting (check the spelling)"
        elif e["type"] == "missing":
            message = "required setting is missing"
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def load_config(path: Path | str) -> Config:
    """Read and validate a configuration file.

    Parameters
    ----------
    path
        YAML configuration file.

    Returns
    -------
    Config
        The validated configuration, with relative paths resolved against the file's folder.

    Raises
    ------
    ConfigError
        If the file cannot be read, is not valid YAML, or does not pass validation.
    """
    path = Path(path).expanduser()
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as err:
        raise ConfigError(f"cannot read configuration {path}: {err}") from err
    except yaml.YAMLError as err:
        raise ConfigError(f"configuration {path} is not valid YAML: {err}") from err
    if not isinstance(data, dict):
        raise ConfigError(f"configuration {path} must be a YAML mapping of settings")
    try:
        return Config.model_validate(data, context={"base_dir": path.resolve().parent})
    except ValidationError as err:
        raise ConfigError(
            f"configuration {path} has problems:\n{_format_validation_error(err)}"
        ) from err


# ---- Template ---------------------------------------------------------------------------

#: Example values for the required settings in the template written by `anzu init`.
_EXAMPLE = {
    "project": "my_study",
    "output_dir": "/path/outside/the/repository/anzu_output",
    "samples": [
        {
            "id": "section_A",
            "transcriptomics": {"type": "xenium", "path": "/path/to/xenium/section_A/outs"},
            "protein": {"image": "/path/to/protein/section_A_registered.ome.tif"},
        }
    ],
}


def _wrap_comment(text: str, indent: str, width: int = 92) -> list[str]:
    """Wrap a description into YAML comment lines.

    Parameters
    ----------
    text
        Description text.
    indent
        Leading spaces of the setting the comment belongs to.
    width
        Maximum line length.

    Returns
    -------
    list of str
        Comment lines starting with ``#``.
    """
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(indent) + 2 + len(line) + len(word) + 1 > width and line:
            lines.append(f"{indent}# {line}")
            line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        lines.append(f"{indent}# {line}")
    return lines


def _yaml_value(value: object) -> str:
    """Format a default value as inline YAML.

    Parameters
    ----------
    value
        The value.

    Returns
    -------
    str
        One-line YAML, for example ``[]`` or ``{default: cell}``.
    """
    if isinstance(value, Path):
        value = str(value)
    text = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=10_000)
    return text.strip().removesuffix("...").strip()


def _section_type(annotation: object) -> type[BaseModel] | None:
    """Return the section model of a field's type, also when the section is optional.

    Parameters
    ----------
    annotation
        A field's type, for example ``ProteinConfig`` or ``ProteinConfig | None``.

    Returns
    -------
    type or None
        The model class, or None when the field is not a section.
    """
    if typing.get_origin(annotation) in (list, dict):
        return None  # a list or map of sections: see _item_type
    candidates = typing.get_args(annotation) or (annotation,)
    for candidate in candidates:
        if typing.get_origin(candidate) in (Annotated, typing.Union, types.UnionType):
            # One of several forms (``cells``): look inside.
            section = _section_type(candidate)
            if section is not None:
                return section
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _item_type(annotation: object) -> type[BaseModel] | None:
    """Return the section model of a list or map of sections (``list[SampleConfig]``).

    Parameters
    ----------
    annotation
        A field's type.

    Returns
    -------
    type or None
        The model of the items (for a map, of the values), or None.
    """
    if typing.get_origin(annotation) not in (list, dict):
        return None
    candidate = typing.get_args(annotation)[-1]
    if isinstance(candidate, type) and issubclass(candidate, BaseModel):
        return candidate
    return None


def _defaults(model: type[BaseModel]) -> dict:
    """Default values of a section's optional settings, as JSON-like values.

    Parameters
    ----------
    model
        The section's model class.

    Returns
    -------
    dict
        Setting name to default (nested sections as dicts).
    """
    values = {}
    for name, field in model.model_fields.items():
        if field.is_required():
            continue
        value = field.get_default(call_default_factory=True)
        values[name] = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    return values


def _render_items(item: type[BaseModel], name: str, value: list | dict, indent: str) -> list[str]:
    """Render a list or map of sections, one section per item.

    Parameters
    ----------
    item
        The model of each item.
    name
        The setting's name.
    value
        The items: a list (rendered as ``- key: ...`` entries) or a map (one key per item).
    indent
        Leading spaces of the setting.

    Returns
    -------
    list of str
        YAML lines.
    """
    lines = [f"{indent}{name}:"]
    if isinstance(value, dict):
        for key, values in value.items():
            lines.append(f"{indent}  {key}:")
            lines += _render_model(item, values, indent + "    ")
        return lines
    for values in value:
        rendered = _render_model(item, values, indent + "    ")
        first = _first_key_line(rendered)
        rendered[first] = indent + "  - " + rendered[first].lstrip()
        lines += rendered
    return lines


def _render_model(model: type[BaseModel], values: dict, indent: str) -> list[str]:
    """Render a configuration section as commented YAML lines.

    Parameters
    ----------
    model
        The section's model class (for descriptions and nested sections).
    values
        The values to write (defaults merged with examples).
    indent
        Leading spaces for this section's keys.

    Returns
    -------
    list of str
        YAML lines.
    """
    lines = []
    for name, field in model.model_fields.items():
        if name not in values:
            continue
        value = values[name]
        if field.description:
            lines += _wrap_comment(field.description, indent)
        annotation = _section_type(field.annotation)
        item = _item_type(field.annotation)
        extra = field.json_schema_extra if isinstance(field.json_schema_extra, dict) else {}
        example = extra.get("example")
        if annotation is not None and isinstance(value, dict):
            lines.append(f"{indent}{name}:")
            lines += _render_model(annotation, value, indent + "  ")
        elif item is not None and value:
            lines += _render_items(item, name, value, indent)
        elif item is not None and example is not None:
            # An empty list or map of sections: show it empty, followed by a commented-out
            # example with every setting of an item, so the template documents them.
            lines.append(f"{indent}{name}: {_yaml_value(value)}")
            if isinstance(example, dict) and isinstance(value, dict):
                filled = {k: {**_defaults(item), **v} for k, v in example.items()}
            else:
                filled = [{**_defaults(item), **example}]
            lines.append(f"{indent}# For example:")
            lines += [f"{indent}# {line[len(indent):]}"
                      for line in _render_items(item, name, filled, indent)]  # fmt: skip
        elif annotation is not None and isinstance(example, dict):
            # A setting that is a word here and can also be a section: show the word, then
            # the section as a commented-out example.
            lines.append(f"{indent}{name}: {_yaml_value(value)}")
            filled = {**_defaults(annotation), **example}
            rendered = [f"{indent}{name}:", *_render_model(annotation, filled, indent + "  ")]
            lines.append(f"{indent}# Or, for example:")
            lines += [f"{indent}# {line[len(indent) :]}" for line in rendered]
        else:
            lines.append(f"{indent}{name}: {_yaml_value(value)}")
    return lines


def _first_key_line(lines: list[str]) -> int:
    """Index of the first line that is not a comment.

    Parameters
    ----------
    lines
        YAML lines.

    Returns
    -------
    int
        Position of the first setting line.
    """
    return next(i for i, line in enumerate(lines) if not line.lstrip().startswith("#"))


def render_template() -> str:
    """Write the commented configuration template that `anzu init` produces.

    The template is generated from the configuration models, so it always lists every
    setting with its current default and description.

    Returns
    -------
    str
        YAML text.
    """
    example = Config.model_validate(_EXAMPLE).model_dump(mode="json")
    # Show the example's own sample (with all its defaults), not resolved paths.
    header = [
        "# anzu configuration.",
        "# Only project, output_dir and the sample inputs are required; every other setting",
        "# shows its default. Relative paths are resolved against this file's folder.",
        "",
    ]
    return "\n".join(header + _render_model(Config, example, "")) + "\n"
