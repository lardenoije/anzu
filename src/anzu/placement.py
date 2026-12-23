"""Placement: how an image lines up with the reference image.

The reference image is the Xenium morphology image, or the protein image itself for a sample
without transcriptomics (:class:`ReferenceGrid`). Two placements are supported
(configuration ``protein.placement``):

- ``reference_grid``: the image was registered and resampled onto the reference image, so
  it has the same size and pixel size. Pixel (i, j) of both images
  covers the same tissue. anzu checks this and refuses images that do not match.
- ``affine``: the protein image keeps its own pixel grid, and a 3 × 3 affine matrix maps
  its pixels to reference µm. anzu then works in the protein image's own resolution by
  transforming cell outlines, never by resampling the image.

Either way the result is one matrix, protein pixels to reference µm, used by every later
step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

from anzu.config import ProteinConfig, StructureInput
from anzu.findings import Finding
from anzu.geometry import image_footprint, matrix_pixel_size, read_affine_csv, scale_matrix
from anzu.io.protein import ProteinImageInfo


@dataclass(frozen=True)
class ReferenceGrid:
    """Size and pixel size of a sample's reference image.

    Parameters
    ----------
    name
        How messages name the image: ``"Xenium"`` or ``"protein"`` (image).
    image_shape
        (height, width) in pixels.
    pixel_size_um
        Pixel size in µm per pixel.
    """

    name: str
    image_shape: tuple[int, int]
    pixel_size_um: float

    @property
    def extent_um(self) -> tuple[float, float]:
        """(width, height) of the image, in µm."""
        return (self.image_shape[1] * self.pixel_size_um, self.image_shape[0] * self.pixel_size_um)


@dataclass
class PlacementResult:
    """Result of the placement check.

    Parameters
    ----------
    placement
        ``"reference_grid"`` or ``"affine"``, or ``"reference"`` for a protein image that is
        itself the reference.
    matrix
        3 × 3 matrix from protein image pixels to reference µm (None if it could not be
        determined).
    implied_pixel_size_um
        Protein pixel size implied by the matrix, in µm.
    overlap_fraction
        Fraction of the reference image area covered by the protein image (0 to 1).
    findings
        Pass, warn and fail messages.
    """

    placement: str
    matrix: np.ndarray | None
    implied_pixel_size_um: float | None
    overlap_fraction: float | None
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True if later steps can use the placement (no failed check)."""
        return self.matrix is not None and not any(f.level == "fail" for f in self.findings)


def check_placement(
    sample_id: str,
    reference: ReferenceGrid,
    protein: ProteinImageInfo,
    settings: ProteinConfig | StructureInput,
    what: str = "protein image",
) -> PlacementResult:
    """Check how an image lines up with the reference and build the pixel-to-µm matrix.

    Used for the protein image and for structure images, which are placed the same way.

    Parameters
    ----------
    sample_id
        Sample ID (for messages).
    reference
        Name, size and pixel size of the reference image.
    protein
        Protein image metadata.
    settings
        The image's settings (placement, transform file and format).
    what
        How messages name the image, for example ``"protein image"``.

    Returns
    -------
    PlacementResult
        Matrix, overlap and findings.
    """
    findings: list[Finding] = []

    def add(level: str, message: str) -> None:
        findings.append(Finding(level, "placement", message, sample_id))

    ref_shape = reference.image_shape
    if settings.placement == "reference_grid":
        prot_shape = protein.shape[1:]
        if tuple(prot_shape) != tuple(ref_shape):
            add(
                "fail",
                f"{what} is {prot_shape[1]} × {prot_shape[0]} px but the {reference.name} image "
                f"is {ref_shape[1]} × {ref_shape[0]} px, so it is not on the reference grid. "
                f"Export the registered image at the {reference.name} size, or use placement: "
                "affine with a transform.",
            )
            return PlacementResult(settings.placement, None, None, None, findings)
        if protein.pixel_size_um is None:
            add("info", f"{what} has no pixel size; using the {reference.name} pixel size")
        elif not np.isclose(protein.pixel_size_um, reference.pixel_size_um, rtol=1e-3):
            add(
                "fail",
                f"{what} pixel size {protein.pixel_size_um:.5f} µm differs from the "
                f"{reference.name} pixel size {reference.pixel_size_um:.5f} µm although the image "
                "sizes match",
            )
            return PlacementResult(settings.placement, None, None, None, findings)
        add("pass", f"{what} is on the reference grid (same size and pixel size)")
        matrix = scale_matrix(reference.pixel_size_um)
        return PlacementResult(settings.placement, matrix, reference.pixel_size_um, 1.0, findings)

    # Affine placement.
    try:
        matrix = read_affine_csv(
            settings.transform, settings.transform_format, reference.pixel_size_um
        )
    except (OSError, ValueError) as err:
        add("fail", f"cannot use the transform: {err}")
        return PlacementResult(settings.placement, None, None, None, findings)
    implied = matrix_pixel_size(matrix)
    if protein.pixel_size_um is not None and not np.isclose(
        implied, protein.pixel_size_um, rtol=0.05
    ):
        add(
            "warn",
            f"the transform implies a {what} pixel size of {implied:.4f} µm, but the image "
            f"metadata says {protein.pixel_size_um:.4f} µm; check the transform format "
            f"(transform_format: {settings.transform_format})",
        )
    area = shapely.box(0, 0, *reference.extent_um)
    footprint = image_footprint(protein.shape[1:], matrix)
    overlap = shapely.area(shapely.intersection(area, footprint)) / shapely.area(area)
    if overlap == 0:
        add("fail", f"the transformed {what} does not overlap the {reference.name} image at all")
    elif overlap < 0.9:
        add("warn", f"the {what} covers only {overlap:.0%} of the {reference.name} image")
    else:
        add(
            "pass",
            f"affine transform loaded; the {what} covers {overlap:.0%} of the "
            f"{reference.name} image",
        )
    return PlacementResult(settings.placement, matrix, implied, float(overlap), findings)
