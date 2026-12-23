"""Normalization of RNA counts and protein intensities before clustering.

RNA (default, Marco Salas et al. 2025): divide each cell's counts by its total gene counts,
multiply by a small target (100), take ``log1p``, then scale each gene to mean 0 and
standard deviation 1. Option ``area``: divide by the cell's area relative to the median area
instead (Atta et al. 2024), which keeps real differences in total counts between cell types.

Protein (default; Hickey et al. 2021 and Hunter et al. 2024):

1. subtract the channel's background, estimated per section by ``anzu qc``;
2. ``arcsinh(x / cofactor)``, which is close to linear for small values and logarithmic for
   large ones (option ``none`` skips this, giving z-score only);
3. z-score each channel within each section (mean 0, standard deviation 1 over the cells of
   that section). This removes intensity differences between sections, assuming the
   sections have a similar mix of cell types.

The automatic cofactor (five times the background spread, at least one intensity step for
integer images) is anzu's own heuristic, not a published method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def rna_size_factors(
    totals: np.ndarray, area_um2: np.ndarray | None, method: str, target_sum: float
) -> np.ndarray:
    """Size factor per cell: counts are divided by it before ``log1p``.

    Parameters
    ----------
    totals
        Total gene counts per cell.
    area_um2
        Cell area in µm² (only for ``method="area"``).
    method
        ``"library_size"`` or ``"area"``.
    target_sum
        Counts per cell after library-size normalization.

    Returns
    -------
    numpy.ndarray
        Size factors (positive; cells with no counts or no area get 1, so they stay zero).
    """
    if method == "library_size":
        factors = np.asarray(totals, dtype=np.float64) / target_sum
    elif method == "area":
        area = np.asarray(area_um2, dtype=np.float64)
        factors = area / np.nanmedian(area[area > 0])
    else:
        raise ValueError(f"unknown size factor {method!r}")
    return np.where(np.isfinite(factors) & (factors > 0), factors, 1.0)


def normalize_rna(counts: sparse.spmatrix | np.ndarray, factors: np.ndarray) -> sparse.csr_matrix:
    """Divide counts by the size factors and take ``log1p``.

    Parameters
    ----------
    counts
        Cells by genes, raw counts.
    factors
        Size factor per cell (:func:`rna_size_factors`).

    Returns
    -------
    scipy.sparse.csr_matrix
        ``log1p(counts / factor)``, float32 (zeros stay zero, so the matrix stays sparse).
    """
    matrix = sparse.csr_matrix(counts, dtype=np.float32)
    scaled = sparse.diags((1.0 / factors).astype(np.float32)) @ matrix
    scaled = sparse.csr_matrix(scaled)
    scaled.data = np.log1p(scaled.data)
    return scaled


def auto_cofactor(spread: float, integer_image: bool) -> float:
    """Automatic arcsinh cofactor for one channel and section (anzu's heuristic).

    Parameters
    ----------
    spread
        Background spread (1.4826 times the median absolute deviation), intensity units.
    integer_image
        True for integer images, where one intensity step is the smallest meaningful value.

    Returns
    -------
    float
        Five times the spread, at least 1 for integer images (and at least 1e-6 otherwise).
    """
    floor = 1.0 if integer_image else 1e-6
    spread = spread if np.isfinite(spread) else 0.0
    return float(max(5.0 * spread, floor))


def normalize_protein(
    values: pd.DataFrame,
    sample: np.ndarray,
    background: pd.DataFrame,
    transform: str,
    cofactor: str | float,
    integer_image: bool,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Background subtraction, optional arcsinh, and z-score per channel within each section.

    Parameters
    ----------
    values
        Cells by channels, per-cell mean intensities.
    sample
        Sample ID of each cell.
    background
        Indexed by (sample_id, channel), columns ``background`` and ``background_spread``
        (from ``tables/qc_channels.csv``). Missing entries count as zero background.
    transform
        ``"arcsinh"`` or ``"none"``.
    cofactor
        ``"auto"`` or a fixed number.
    integer_image
        Whether the images have integer intensities (for the automatic cofactor).

    Returns
    -------
    tuple
        The normalized matrix (cells by channels, float32; NaN only where the input was) and
        a table with the background and cofactor used per sample and channel.
    """
    x = values.to_numpy(np.float64).copy()
    out = np.zeros_like(x)
    used = []
    for s in pd.unique(sample):
        rows = sample == s
        for j, channel in enumerate(values.columns):
            key = (s, channel)
            bg = float(background.loc[key, "background"]) if key in background.index else 0.0
            spread = (
                float(background.loc[key, "background_spread"])
                if key in background.index
                else float("nan")
            )
            bg = bg if np.isfinite(bg) else 0.0
            v = x[rows, j] - bg
            c = float("nan")
            if transform == "arcsinh":
                c = auto_cofactor(spread, integer_image) if cofactor == "auto" else float(cofactor)
                v = np.arcsinh(v / c)
            mean, sd = np.nanmean(v), np.nanstd(v)
            out[rows, j] = (v - mean) / sd if sd > 0 else 0.0
            used.append({"sample_id": s, "channel": channel, "background": bg, "cofactor": c})
    return out.astype(np.float32), pd.DataFrame(used)
