"""Shared figure style: colors and matplotlib settings for every report figure.

Colors follow a validated reference palette (categorical hues in a fixed order, checked for
color-vision deficiency) and a fixed status palette. Rules used throughout:

- categorical colors are assigned in the order of ``CATEGORICAL``, never cycled or reused;
- status colors (good, warning, critical) are only used for pass, warn and fail states,
  always with a text label;
- text, axes and grids use neutral grays, never a series color.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")  # figures are written to files; no screen needed

import matplotlib.pyplot as plt

#: Categorical hues, light mode, in their fixed order.
CATEGORICAL: tuple[str, ...] = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
)  # fmt: skip

#: Status colors, reserved for pass, warn and fail.
STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#b5b4ae"  # neutral gray for context marks (for example cells without a problem)
GRID = "#e6e5e0"


def signed_log10(values: np.ndarray) -> np.ndarray:
    """Return log10(x + 1) for x >= 0 and -log10(|x| + 1) for x < 0 (NaN stays NaN).

    Parameters
    ----------
    values
        Intensities (any sign).

    Returns
    -------
    numpy.ndarray
        Transformed values, same shape.
    """
    return np.sign(values) * np.log10(np.abs(values) + 1)


def apply_style() -> None:
    """Set matplotlib defaults for report figures."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "font.size": 9,
            "text.color": TEXT_PRIMARY,
        }
    )


def save(fig: plt.Figure, folder: Path, name: str) -> Path:
    """Save a figure as PNG (for the report) and SVG (for editing), then close it.

    Parameters
    ----------
    fig
        The figure.
    folder
        Output folder.
    name
        File name without extension.

    Returns
    -------
    Path
        Path of the PNG file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / f"{name}.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    return png
