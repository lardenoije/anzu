"""Overlay figure for one region: images, cell outlines and transcripts on top of each other.

Used to look at a region by eye, for example where the registration check reports a large
offset, or where the cell outlines look wrong. The region is a square given by its center and
side in µm (reference frame). The panels depend on what the sample has: without a protein
image there is nothing to lay over the Xenium image, and without transcriptomics the protein
image is the only one and there are no transcripts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import shapely

from anzu.config import Config
from anzu.inputs import inspect_sample
from anzu.outputs import folder
from anzu.plots.scalebar import ON_DARK, add_scale_bar
from anzu.plots.style import CATEGORICAL, TEXT_SECONDARY, apply_style, plt, save
from anzu.qc.registration import protein_tile
from anzu.sources import OutlineSource, XeniumSource, sources_for


def _outlines_in_box(
    cells: XeniumSource | OutlineSource, kind: str, box: shapely.Polygon
) -> list[np.ndarray]:
    """Outlines that intersect a box, as coordinate arrays in µm.

    Parameters
    ----------
    cells
        The sample's cell source.
    kind
        ``"cell"`` or ``"nucleus"``.
    box
        Region in µm.

    Returns
    -------
    list of numpy.ndarray
        Exterior coordinates of each intersecting, non-degenerate outline.
    """
    try:
        frame = cells.outlines(kind)
    except FileNotFoundError:
        return []
    geoms = frame.geometry.to_numpy()
    hits = shapely.intersects(geoms, box) & ~frame["degenerate"].to_numpy()
    return [np.asarray(g.exterior.coords) for g in geoms[hits]]


def _transcripts_in_box(path: Path, x0: float, x1: float, y0: float, y1: float) -> pd.DataFrame:
    """Transcripts with quality value 20 or more inside a box (µm).

    Parameters
    ----------
    path
        Xenium output folder.
    x0, x1, y0, y1
        Box limits in µm.

    Returns
    -------
    pandas.DataFrame
        Columns ``feature_name``, ``x_location``, ``y_location`` (empty if no transcripts).
    """
    file = Path(path) / "transcripts.parquet"
    if not file.is_file():
        return pd.DataFrame(columns=["feature_name", "x_location", "y_location"])
    x, y, qv = ds.field("x_location"), ds.field("y_location"), ds.field("qv")
    condition = (x >= x0) & (x < x1) & (y >= y0) & (y < y1) & (qv >= 20)
    table = ds.dataset(file).to_table(
        columns=["feature_name", "x_location", "y_location"], filter=condition
    )
    frame = table.to_pandas()
    frame["feature_name"] = frame["feature_name"].astype(str)
    return frame


def _stretch(image: np.ndarray) -> np.ndarray:
    """Scale an image to 0 to 1 between its 1st and 99.5th percentiles, for display.

    Parameters
    ----------
    image
        Image.

    Returns
    -------
    numpy.ndarray
        Display values.
    """
    lo, hi = np.percentile(image, [1, 99.5])
    return np.clip((image - lo) / ((hi - lo) or 1), 0, 1)


def make_overlay(
    config: Config,
    sample_id: str,
    center_um: tuple[float, float],
    size_um: float = 150.0,
    channels: list[str] | None = None,
    genes: list[str] | None = None,
    max_genes: int = 6,
) -> Path:
    """Draw the overlay figure for one region and save it in the output folder.

    Panels: Xenium DAPI with cell (solid) and nucleus (dashed) outlines; protein DAPI with
    the same outlines; the two DAPI images on top of each other (magenta and green); one
    panel per requested protein channel; and the transcripts of the requested genes (or
    the most frequent genes in the region) on the Xenium DAPI. Panels of a modality that the
    sample does not have are left out.

    Parameters
    ----------
    config
        The configuration.
    sample_id
        Sample to show.
    center_um
        (x, y) center of the region in µm.
    size_um
        Side of the square region in µm.
    channels
        Protein channels to show in addition to DAPI.
    genes
        Genes whose transcripts to show; by default the most frequent in the region.
    max_genes
        Maximum number of genes shown (each gets its own color).

    Returns
    -------
    Path
        The PNG file.
    """
    sample = next((s for s in config.samples if s.id == sample_id), None)
    if sample is None:
        raise ValueError(f"sample {sample_id!r} is not in the configuration")
    if sample.protein is None and channels:
        raise ValueError(f"sample {sample_id!r} has no protein image, so --channel cannot be used")
    if sample.transcriptomics is None and genes:
        raise ValueError(f"sample {sample_id!r} has no transcriptomics, so --gene cannot be used")
    inp = inspect_sample(sample, config)
    if not inp.usable:
        raise ValueError(f"sample {sample_id!r} has unusable inputs; run anzu inspect")
    src = sources_for(sample, inp)
    ps = src.frame.pixel_size_um
    reference = src.frame.nuclear_image()
    protein = None if src.protein is None else src.protein.image()
    size = round(size_um / ps)
    x0 = round(center_um[0] / ps) - size // 2
    y0 = round(center_um[1] / ps) - size // 2
    extent = (x0 * ps, (x0 + size) * ps, (y0 + size) * ps, y0 * ps)  # left, right, bottom, top
    box = shapely.box(extent[0], extent[3], extent[1], extent[2])

    def protein_region(name: str) -> np.ndarray:
        return protein_tile(
            protein, protein.channel_index(name), src.protein.matrix, ps, y0, x0, size
        )

    ref_dapi = reference.read(y0, y0 + size, x0, x0 + size).astype(float)
    cells = _outlines_in_box(src.cells, "cell", box)
    nuclei = _outlines_in_box(src.cells, "nucleus", box)
    shown: list[str] = []
    if sample.transcriptomics is not None:
        tx = _transcripts_in_box(
            sample.transcriptomics.path, extent[0], extent[1], extent[3], extent[2]
        )
        if genes:
            tx = tx[tx["feature_name"].isin(genes)]
            shown = [g for g in genes if g in set(tx["feature_name"])][:max_genes]
        else:
            counts = tx[~tx["feature_name"].str.contains("Control|Codeword|BLANK", regex=True)]
            shown = list(counts["feature_name"].value_counts().index[:max_genes])

    stain = sample.protein.nuclear_channel if src.frame.source == "protein" else "Xenium DAPI"
    panels: list[tuple[str, np.ndarray | None]] = [(stain, _stretch(ref_dapi))]
    if sample.has("rna", "protein"):
        prot_dapi = protein_region(src.protein.nuclear_channel)
        panels += [("protein DAPI", _stretch(prot_dapi)),
                   ("DAPI overlay: Xenium magenta, protein green", None)]  # fmt: skip
    panels += [(name, _stretch(protein_region(name))) for name in (channels or [])]
    if sample.has("rna"):
        panels.append(("transcripts on Xenium DAPI", _stretch(ref_dapi)))

    apply_style()
    n_cols = min(len(panels), 3)
    n_rows = int(np.ceil(len(panels) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 4.4 * n_rows), squeeze=False, layout="constrained"
    )
    for ax in axes.ravel()[len(panels) :]:
        ax.axis("off")
    for ax, (title, image) in zip(axes.ravel(), panels, strict=False):
        if image is None:
            a, b = _stretch(ref_dapi), _stretch(prot_dapi)
            ax.imshow(np.dstack([a, b, a]), extent=extent, interpolation="nearest")
        else:
            ax.imshow(image, cmap="gray", extent=extent, interpolation="nearest")
        if title.startswith("transcripts"):
            for i, gene in enumerate(shown):
                pts = tx[tx["feature_name"] == gene]
                ax.scatter(pts["x_location"], pts["y_location"], s=6, color=CATEGORICAL[i],
                           linewidths=0, label=f"{gene} ({len(pts)})")  # fmt: skip
            if shown:
                ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7, markerscale=2,
                          frameon=False, labelcolor=TEXT_SECONDARY)  # fmt: skip
        elif image is not None:
            for coords in cells:
                ax.plot(coords[:, 0], coords[:, 1], color="#f0efec", linewidth=0.6, alpha=0.8)
            for coords in nuclei:
                ax.plot(
                    coords[:, 0],
                    coords[:, 1],
                    color="#f0efec",
                    linewidth=0.5,
                    alpha=0.6,
                    linestyle="--",
                )
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
        if config.figures.scale_bar:
            add_scale_bar(ax, color=ON_DARK)
    fig.suptitle(
        f"{sample_id}: region of {size_um:g} µm around ({center_um[0]:.0f}, {center_um[1]:.0f}) µm",
        fontsize=10,
    )
    name = f"overlay_{sample_id}_{center_um[0]:.0f}_{center_um[1]:.0f}"
    return save(fig, folder(config.output_dir, "figures"), name)
