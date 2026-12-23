"""Figures for the RNA–protein agreement step."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from anzu.agreement import COMBINATIONS, COUNT_BINS
from anzu.plots.style import (
    CATEGORICAL,
    MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    apply_style,
    plt,
    save,
)


def _sample_colors(samples: list[str]) -> dict[str, str]:
    """One color per sample in the fixed categorical order (gray beyond eight samples).

    Parameters
    ----------
    samples
        Sample IDs.

    Returns
    -------
    dict
        Sample ID to color.
    """
    if len(samples) > len(CATEGORICAL):
        return dict.fromkeys(samples, MUTED)
    return {s: CATEGORICAL[i] for i, s in enumerate(samples)}


def plot_fold_enrichment(table: pd.DataFrame, folder: Path) -> Path:
    """Fold enrichment with confidence intervals per pair, sample and compartment combination.

    Parameters
    ----------
    table
        The agreement table.
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    pairs = list(dict.fromkeys(table["gene"] + " / " + table["protein"]))
    samples = [s for s in dict.fromkeys(table["sample_id"]) if s != "pooled"]
    colors = _sample_colors(samples)
    n = len(COMBINATIONS)
    fig, axes = plt.subplots(1, n, figsize=(2.9 * n, 0.45 * len(pairs) + 1.8), sharey=True,
                             squeeze=False, layout="constrained")  # fmt: skip
    offsets = np.linspace(-0.25, 0.25, len(samples) + 1)
    finite = table["fold_enrichment"].replace([np.inf, -np.inf], np.nan).dropna()
    upper = max(4.0, float(finite.max()) * 1.2) if len(finite) else 4.0
    for ax, (p_comp, r_comp) in zip(axes.ravel(), COMBINATIONS, strict=True):
        part = table[
            (table["protein_compartment"] == p_comp) & (table["rna_compartment"] == r_comp)
        ]
        for j, sample in enumerate([*samples, "pooled"]):
            rows = part[part["sample_id"] == sample]
            for _, r in rows.iterrows():
                y = pairs.index(f"{r['gene']} / {r['protein']}") + offsets[j]
                color = TEXT_PRIMARY if sample == "pooled" else colors[sample]
                marker = "D" if sample == "pooled" else "o"
                if np.isfinite(r["fold_ci_low"]):
                    ax.plot([r["fold_ci_low"], r["fold_ci_high"]], [y, y], color=color,
                            linewidth=1.2)  # fmt: skip
                if np.isfinite(r["fold_enrichment"]):
                    ax.scatter(r["fold_enrichment"], y, s=26, color=color, marker=marker,
                               edgecolors="white", linewidths=1, zorder=3)  # fmt: skip
        ax.axvline(1, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        ax.set_xscale("log")
        ax.set_xlim(0.4, upper)
        ticks = [t for t in (0.5, 1, 2, 4, 8, 16, 32) if t <= upper]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"protein {p_comp}\nRNA {r_comp}", fontsize=9)
        ax.set_xlabel("fold enrichment")
        ax.set_yticks(range(len(pairs)), pairs)
        ax.grid(axis="y", visible=False)
    axes.ravel()[0].invert_yaxis()
    handles = [Line2D([], [], color=colors[s], marker="o", linestyle="", label=s) for s in samples]
    handles.append(Line2D([], [], color=TEXT_PRIMARY, marker="D", linestyle="", label="pooled"))
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 6))
    return save(fig, folder, "agreement_fold")


def plot_percentile_bins(
    data: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], folder: Path
) -> Path:
    """Protein percentile (within sample) by transcript count, per pair and sample.

    Parameters
    ----------
    data
        Per (sample ID, "gene / protein"): transcript counts and protein percentiles of the
        cells (whole cell).
    folder
        Figure folder.

    Returns
    -------
    Path
        The PNG file.
    """
    apply_style()
    samples = list(dict.fromkeys(k[0] for k in data))
    pairs = list(dict.fromkeys(k[1] for k in data))
    fig, axes = plt.subplots(len(pairs), len(samples), sharey=True, squeeze=False,
                             figsize=(2.6 * len(samples), 2.1 * len(pairs) + 0.4),
                             layout="constrained")  # fmt: skip
    for i, pair in enumerate(pairs):
        for j, sample in enumerate(samples):
            ax = axes[i, j]
            if (sample, pair) not in data:
                ax.axis("off")
                continue
            counts, pct = data[(sample, pair)]
            bins = np.minimum(counts, 3).astype(int)
            groups = [pct[bins == b] for b in range(len(COUNT_BINS))]
            present = [b for b, g in enumerate(groups) if len(g)]
            ax.boxplot(
                [groups[b] for b in present],
                positions=present,
                widths=0.6,
                showfliers=False,
                patch_artist=True,
                boxprops={"facecolor": CATEGORICAL[0], "edgecolor": CATEGORICAL[0]},
                medianprops={"color": "white", "linewidth": 1.5},
                whiskerprops={"color": CATEGORICAL[0]},
                capprops={"color": CATEGORICAL[0]},
            )
            for b in present:
                ax.text(b, 101, f"{len(groups[b]):,}", ha="center", va="bottom", fontsize=6,
                        color=TEXT_SECONDARY)  # fmt: skip
            ax.set_xticks(range(len(COUNT_BINS)), COUNT_BINS)
            ax.set_ylim(0, 110)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(sample)
            if j == 0:
                ax.set_ylabel(f"{pair}\nprotein percentile", fontsize=8)
            if i == len(pairs) - 1:
                ax.set_xlabel("transcripts per cell")
    return save(fig, folder, "agreement_percentiles")
