"""Figures for the protein quantification step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from anzu.plots.style import (
    CATEGORICAL,
    MUTED,
    TEXT_SECONDARY,
    apply_style,
    plt,
    save,
    signed_log10,
)
from anzu.quantify import COMPARTMENTS, QuantResult


def _sample_colors(results: list[QuantResult]) -> dict[str, str]:
    """One color per sample, in the fixed categorical order.

    With more samples than categorical colors, all samples are drawn in a neutral gray
    instead (colors are never reused for different samples).

    Parameters
    ----------
    results
        Quantification results.

    Returns
    -------
    dict
        Sample ID to color.
    """
    if len(results) > len(CATEGORICAL):
        return {r.sample_id: MUTED for r in results}
    return {r.sample_id: CATEGORICAL[i] for i, r in enumerate(results)}


def _sample_legend(fig: plt.Figure, colors: dict[str, str]) -> None:
    """Add a legend of the samples below the panels.

    Parameters
    ----------
    fig
        The figure.
    colors
        Sample ID to color.
    """
    if len(set(colors.values())) < len(colors):
        return  # all gray: a legend would not identify anything
    handles = [Line2D([], [], color=c, label=s) for s, c in colors.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6))


def plot_channel_distributions(results: list[QuantResult], folder: Path) -> Path:
    """Distribution of the per-cell mean intensity, one panel per channel.

    Uses the whole-cell compartment. Values are shown on a log scale (log10 of mean + 1),
    because intensities of most markers are strongly skewed. Background-subtracted channels
    (Xenium Protein) can have negative means; those are shown as -log10(|mean| + 1), so the
    axis is continuous through zero and unchanged for positive values.

    Parameters
    ----------
    results
        Quantification results of the samples.
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    channels = list(dict.fromkeys(c for r in results for c in r.channels))
    n_cols = min(4, len(channels))
    n_rows = int(np.ceil(len(channels) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 2.4 * n_rows + 0.5),
                             squeeze=False, layout="constrained")  # fmt: skip
    colors = _sample_colors(results)
    for ax in axes.ravel()[len(channels) :]:
        ax.axis("off")
    for ax, channel in zip(axes.ravel(), channels, strict=False):
        values = {
            r.sample_id: signed_log10(r.stats["mean"][0, r.channels.index(channel)])
            for r in results
            if channel in r.channels
        }
        finite = np.concatenate([v[np.isfinite(v)] for v in values.values()])
        if len(finite) == 0:
            ax.set_title(channel)
            continue
        lo, hi = np.percentile(finite, [0.1, 99.9])
        hi = hi if hi > lo else lo + 1
        for sample, v in values.items():
            v = v[np.isfinite(v)]
            ax.hist(np.clip(v, lo, hi), bins=60, range=(lo, hi), histtype="step",
                    color=colors[sample], linewidth=1.2, density=True)  # fmt: skip
        ax.set_title(channel)
        ax.set_xlabel("log10(cell mean + 1)" if (finite >= 0).all()
                      else "sign × log10(|cell mean| + 1)")  # fmt: skip
        ax.set_yticks([])
    _sample_legend(fig, colors)
    return save(fig, folder, "quantify_channel_distributions")


def plot_compartment_ratio(results: list[QuantResult], folder: Path) -> Path:
    """Median nucleus-to-cytoplasm intensity ratio per channel and sample (log2).

    A nuclear marker such as DAPI should sit well to the right of zero, a membrane or
    cytoplasmic marker at or left of zero. Cells without nucleus or cytoplasm pixels are
    left out.

    Parameters
    ----------
    results
        Quantification results of the samples.
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    channels = list(dict.fromkeys(c for r in results for c in r.channels))
    colors = _sample_colors(results)
    nucleus, cytoplasm = COMPARTMENTS.index("nucleus"), COMPARTMENTS.index("cytoplasm")
    fig, ax = plt.subplots(figsize=(6, 0.32 * len(channels) + 1.4), layout="constrained")
    for r in results:
        for c, channel in enumerate(r.channels):
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.log2(
                    (r.stats["mean"][nucleus, c] + 1) / (r.stats["mean"][cytoplasm, c] + 1)
                )
            ratio = ratio[np.isfinite(ratio)]
            if len(ratio):
                ax.scatter(np.median(ratio), channels.index(channel), s=40,
                           color=colors[r.sample_id], edgecolors="white", linewidths=1.5,
                           zorder=3)  # fmt: skip
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(range(len(channels)), channels)
    ax.invert_yaxis()
    ax.set_xlabel("median log2((nucleus mean + 1) / (cytoplasm mean + 1))")
    ax.grid(axis="y", visible=False)
    _sample_legend(fig, colors)
    return save(fig, folder, "quantify_compartment_ratio")


def plot_dapi_correlation(results: list[QuantResult], warn: float, folder: Path) -> Path:
    """Histogram of the per-cell correlation between protein DAPI and Xenium DAPI.

    Parameters
    ----------
    results
        Quantification results of the samples.
    warn
        Warning threshold for the median correlation (reference line).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.0), squeeze=False, layout="constrained")
    for ax, r in zip(axes.ravel(), results, strict=True):
        values = r.dapi_r[np.isfinite(r.dapi_r)]
        ax.hist(values, bins=50, range=(-1, 1), color=CATEGORICAL[0], rwidth=0.9)
        ax.axvline(warn, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.text(warn, ax.get_ylim()[1] * 0.95, " warn ", color=TEXT_SECONDARY, va="top",
                ha="right", fontsize=8)  # fmt: skip
        ax.set_title(r.sample_id)
        ax.set_xlabel("per-cell DAPI correlation (Pearson r)")
        ax.set_ylabel("cells")
    return save(fig, folder, "quantify_dapi_correlation")
