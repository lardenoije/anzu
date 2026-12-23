"""Where a sample's data comes from: reference frame, cells, and one source per modality.

Each sample is described by separate parts:

- the **reference frame**: the coordinate system everything is placed in (µm, origin at the
  top left, x to the right, y down), with an optional nuclear stain image on it;
- the **cell source**: cell outlines (and nucleus outlines where available) in µm of the
  frame, with the source's own ``cell_id``;
- one source per **feature modality**: ``rna`` (a table of counts per cell) and
  ``protein`` (an image that ``anzu quantify`` measures over the cell outlines);
- **annotation layers** without features: ``structures``, each a channel
  of an image placed on the frame, or ready-made outlines.

The steps ask these objects for data and never call a platform reader directly, so a new
platform (CosMx, MERSCOPE) or another cell source is a new class here, not a change to every
step. The frame, the cells and the RNA come from a Xenium output folder
(:class:`XeniumSource`), and the protein from a multichannel image (:class:`ProteinSource`).
Without transcriptomics the protein image is the frame itself, and the cells come from a file
with outlines (:class:`OutlineSource`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from anzu.cell_input import CellFileInfo, load_outlines
from anzu.config import ProteinConfig, SampleConfig, StructureInput
from anzu.inputs import SampleInputs, StructureInputs
from anzu.io.images import TiledImage
from anzu.io.protein import ProteinImageInfo
from anzu.io.xenium import (
    XeniumCells,
    XeniumInfo,
    platform_centroids,
    read_boundaries,
    read_gene_counts,
    read_split_counts,
    read_xenium_cells,
)


@dataclass(frozen=True)
class Frame:
    """The reference frame of one sample.

    Parameters
    ----------
    sample_id
        Sample ID.
    source
        Where the frame comes from: ``"xenium"`` or ``"protein"``.
    pixel_size_um
        Pixel size of the frame's image, in µm per pixel.
    image_shape
        (height, width) of the frame's image, in pixels.
    image
        The nuclear stain image on the frame's pixel grid (for Xenium the DAPI morphology
        image), or None when the frame has no image.
    image_channel
        Channel index of the nuclear stain in ``image``; None for a one-channel image.
    """

    sample_id: str
    source: str
    pixel_size_um: float
    image_shape: tuple[int, int]
    image: Path | None
    image_channel: int | None = None

    @property
    def extent_um(self) -> tuple[float, float]:
        """(width, height) of the frame's image, in µm."""
        return (self.image_shape[1] * self.pixel_size_um, self.image_shape[0] * self.pixel_size_um)

    def nuclear_image(self) -> TiledImage | None:
        """Open the nuclear stain image on the frame lazily (None without one).

        Returns
        -------
        TiledImage or None
            One-channel image whose pixels are ``pixel_size_um`` wide (a view of one channel
            when the file has several).
        """
        if self.image is None:
            return None
        return TiledImage(self.image, only_channel=self.image_channel)


@dataclass
class CellData:
    """The cells of one sample, as the cell checks need them.

    Parameters
    ----------
    cell_ids
        The source's own cell IDs (strings), in the order of the source's cell table.
    cell_boundaries
        Cell outlines in µm of the frame, indexed by ``cell_id``, with a ``degenerate``
        column.
    nucleus_boundaries
        Nucleus outlines in µm with ``cell_id`` and ``degenerate`` columns, or None.
    platform_centroids
        The source's own centroids (x, y) in µm, in ``cell_ids`` order, or None when the
        source gives none.
    """

    cell_ids: np.ndarray
    cell_boundaries: object
    nucleus_boundaries: object | None
    platform_centroids: np.ndarray | None


class XeniumSource:
    """A Xenium output folder, as the cell source and the RNA source of one sample.

    The cell table is read once per object and kept, because the cells and the RNA come from
    the same file; create one object per sample and let it go when the sample is done, so
    that the tables of several samples are never in memory together.

    Parameters
    ----------
    sample_id
        Sample ID.
    info
        Metadata from the inspect step.
    """

    platform = "xenium"

    def __init__(self, sample_id: str, info: XeniumInfo) -> None:
        self.sample_id = sample_id
        self.info = info
        self.path = Path(info.path)
        self._data: XeniumCells | None = None
        self._with_nuclei = False

    def _read(self, nuclei: bool) -> XeniumCells:
        """Read (or reuse) the cell table and outlines.

        Parameters
        ----------
        nuclei
            Whether nucleus outlines are needed.

        Returns
        -------
        XeniumCells
            Table and outlines.
        """
        if self._data is None or (nuclei and not self._with_nuclei):
            self._data = read_xenium_cells(self.path, nuclei=nuclei)
            self._with_nuclei = nuclei
        return self._data

    # ---- cells ----

    def cells(self) -> CellData:
        """Cell IDs, cell and nucleus outlines, and Xenium's own centroids.

        Returns
        -------
        CellData
            In µm of the frame (Xenium's coordinates are those of its morphology image).
        """
        data = self._read(nuclei=True)
        return CellData(
            cell_ids=data.table.obs["cell_id"].astype(str).to_numpy(),
            cell_boundaries=data.cell_boundaries,
            nucleus_boundaries=data.nucleus_boundaries,
            platform_centroids=platform_centroids(data.table),
        )

    def outlines(self, kind: str) -> object:
        """Cell or nucleus outlines, without reading the cell table.

        Parameters
        ----------
        kind
            ``"cell"`` or ``"nucleus"``.

        Returns
        -------
        geopandas.GeoDataFrame
            Outlines in µm.

        Raises
        ------
        FileNotFoundError
            If the folder has no outlines of that kind.
        """
        return read_boundaries(self.path, kind)

    # ---- RNA ----

    def counts(self) -> object:
        """Cells × genes counts, with the cell table in ``obs``.

        Returns
        -------
        anndata.AnnData
            ``obs`` has ``cell_id`` and Xenium's per-cell values (areas, control counts).
        """
        return self._read(nuclei=self._with_nuclei).table

    def gene_counts(self, genes: list[str]) -> pd.DataFrame:
        """Read the counts of a few genes per cell (see :func:`anzu.io.xenium.read_gene_counts`).

        Parameters
        ----------
        genes
            Gene names.

        Returns
        -------
        pandas.DataFrame
            Cells (by ``cell_id``) × the genes found in the panel.
        """
        return read_gene_counts(self.path, genes)

    def split_counts(self, genes: list[str], min_qv: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Nuclear and cytoplasmic counts of genes (see :func:`anzu.io.xenium.read_split_counts`).

        Parameters
        ----------
        genes
            Gene names.
        min_qv
            Minimum transcript quality value (Phred scale).

        Returns
        -------
        tuple of pandas.DataFrame
            Nuclear and cytoplasmic counts, cells × genes.

        Raises
        ------
        FileNotFoundError
            If the folder has no transcripts table.
        """
        return read_split_counts(self.path, genes, min_qv)


class OutlineSource:
    """Ready-made cell outlines, as the cell source of a sample without transcriptomics.

    Parameters
    ----------
    sample_id
        Sample ID.
    info
        What the inspect step read from the file.
    """

    platform = "outlines"

    def __init__(self, sample_id: str, info: CellFileInfo) -> None:
        self.sample_id = sample_id
        self.info = info

    def cells(self) -> CellData:
        """Cell IDs, and cell and nucleus outlines.

        Returns
        -------
        CellData
            In µm of the frame. There are no centroids from the source to compare with.
        """
        cells = load_outlines(self.info, "cell")
        return CellData(
            cell_ids=cells["cell_id"].astype(str).to_numpy(),
            cell_boundaries=cells,
            nucleus_boundaries=None
            if self.info.n_nuclei is None
            else load_outlines(self.info, "nucleus"),
            platform_centroids=None,
        )

    def outlines(self, kind: str) -> object:
        """Cell or nucleus outlines.

        Parameters
        ----------
        kind
            ``"cell"`` or ``"nucleus"``.

        Returns
        -------
        geopandas.GeoDataFrame
            Outlines in µm.

        Raises
        ------
        FileNotFoundError
            If the file has no outlines of that kind.
        """
        if kind == "nucleus" and self.info.n_nuclei is None:
            raise FileNotFoundError(f"{self.info.file} has no nucleus outlines")
        return load_outlines(self.info, kind)


@dataclass
class ProteinSource:
    """The protein image of one sample, placed on the sample's reference frame.

    Parameters
    ----------
    sample_id
        Sample ID.
    config
        The sample's ``protein`` block.
    info
        Image metadata from the inspect step.
    matrix
        3 × 3 affine matrix from protein image pixels (x, y) to µm of the frame.
    """

    sample_id: str
    config: ProteinConfig
    info: ProteinImageInfo
    matrix: np.ndarray

    @property
    def channel_names(self) -> list[str]:
        """Every channel, after cleaning and renaming, in image order."""
        return list(self.info.channel_names)

    @property
    def channels(self) -> list[str]:
        """The channels anzu measures and checks: every channel not in ``channels.exclude``."""
        return [c for c in self.info.channel_names if c not in self.info.excluded]

    @property
    def nuclear_channel(self) -> str:
        """Name of the nuclear stain channel."""
        return self.config.nuclear_channel

    @property
    def shape_yx(self) -> tuple[int, int]:
        """(height, width) of the image in pixels."""
        return tuple(self.info.shape[1:])

    @property
    def xenium_protein_channels(self) -> list[str]:
        """Channels that are Xenium Protein images (see :mod:`anzu.inputs`)."""
        return list(self.info.xenium_protein_channels)

    def image(self) -> TiledImage:
        """Open the image lazily, with channels addressable by name.

        Returns
        -------
        TiledImage
            The protein image.
        """
        return TiledImage(self.config.image, self.info.channel_names)


@dataclass
class StructureSource:
    """One structure name of one sample: a stained channel placed on the frame, or outlines.

    Parameters
    ----------
    sample_id
        Sample ID.
    config
        The structure entry.
    inputs
        Its inspection result (image metadata and placement).
    """

    sample_id: str
    config: StructureInput
    inputs: StructureInputs

    @property
    def name(self) -> str:
        """Structure name."""
        return self.config.name

    @property
    def source(self) -> str:
        """``"image"``, ``"protein"``, ``"polygons"`` or ``"mask"``."""
        return self.config.source

    @property
    def has_stain(self) -> bool:
        """True when there is a stained channel (also with ready-made outlines and a stain)."""
        return self.config.stain_source is not None

    @property
    def segments(self) -> bool:
        """True when anzu segments the stain (no ready-made outlines)."""
        return self.source in ("image", "protein")

    @property
    def matrix(self) -> np.ndarray:
        """3 × 3 affine matrix from the image's pixels (x, y) to µm of the frame."""
        return self.inputs.placement.matrix

    def image(self) -> TiledImage:
        """Open the image with the structure's channel lazily (channels addressable by name).

        Returns
        -------
        TiledImage
            The structure image, or the protein image for a channel of it.
        """
        info = self.inputs.image
        return TiledImage(info.path, info.channel_names)

    @property
    def nuclear_channel(self) -> str | None:
        """Nuclear channel of a separate structure image, for the registration check.

        None for a channel of the protein image (its registration is checked with the
        protein image) and for outlines.
        """
        return self.config.nuclear_channel if self.config.stain_source == "image" else None


@dataclass
class SampleSources:
    """Every source of one sample.

    Parameters
    ----------
    sample
        The sample's configuration.
    inputs
        The sample's inspection result.
    frame
        The reference frame.
    cells
        The cell source.
    rna
        The RNA source, or None when the sample has no transcriptomics.
    protein
        The protein source, or None when the sample has no protein image.
    structures
        Structure sources by name: the entries that passed inspection.
    """

    sample: SampleConfig
    inputs: SampleInputs
    frame: Frame
    cells: XeniumSource | OutlineSource
    rna: XeniumSource | None
    protein: ProteinSource | None
    structures: dict[str, StructureSource]

    @property
    def sample_id(self) -> str:
        """Sample ID."""
        return self.sample.id


def sources_for(sample: SampleConfig, inputs: SampleInputs) -> SampleSources:
    """Build the sources of one usable sample.

    Parameters
    ----------
    sample
        The sample's configuration.
    inputs
        Its inspection result; ``inputs.usable`` must be True.

    Returns
    -------
    SampleSources
        Frame, cells and modality sources.

    Raises
    ------
    ValueError
        If the sample's inputs are not usable.
    """
    if not inputs.usable:
        raise ValueError(f"sample {sample.id}: the inputs are not usable (see Inputs)")
    reference = inputs.reference
    if sample.reference == "protein":
        # No transcriptomics: the frame is the protein image's own grid, its nuclear channel
        # the frame's nuclear stain, and the cells come from a file.
        rna, cells = None, OutlineSource(sample.id, inputs.cells)
        image = Path(inputs.protein.path)
        channel = inputs.protein.channel_names.index(sample.protein.nuclear_channel)
    else:
        # The frame, the cells and the RNA all come from the Xenium folder. One object serves
        # the last two, so the cell table is read once.
        rna = cells = XeniumSource(sample.id, inputs.xenium)
        image, channel = inputs.xenium.morphology_image, None
    frame = Frame(sample.id, "protein" if rna is None else "xenium", reference.pixel_size_um,
                  reference.image_shape, image, channel)  # fmt: skip
    protein = None
    if sample.protein is not None:
        protein = ProteinSource(sample.id, sample.protein, inputs.protein,
                                inputs.placement.matrix)  # fmt: skip
    # Structure entries that failed inspection are left out (their findings say why).
    structures = {
        entry.name: StructureSource(sample.id, entry, inputs.structures[entry.name])
        for entry in sample.structures
        if entry.name in inputs.structures and inputs.structures[entry.name].ok
    }
    return SampleSources(sample, inputs, frame, cells, rna, protein, structures)
