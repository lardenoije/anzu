"""Scale bars for figures in tissue coordinates.

The bar is a line drawn in data coordinates, so its length is exact in µm whatever the
figure size, and it stays correct in the SVG files when a figure is resized for a paper.
Only its thickness and the label size are in points.

Placement is read from the axis limits. In matplotlib the first limit of an axis is always
at the left (x) or bottom (y) of the panel, also when the axis is inverted (as for the y
axis of tissue maps, which points down). Working from the limits rather than from the data
therefore puts the bar in the requested corner for either axis direction.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib import patheffects

from anzu.plots.style import SURFACE, TEXT_PRIMARY, plt

#: Color for a scale bar on a dark background (images, black map backgrounds).
ON_DARK = "#ffffff"

#: Color for a scale bar on the light figure surface.
ON_LIGHT = TEXT_PRIMARY

#: The ``gid`` of the bar's line, so the bar can be found in an axes or in the SVG file
#: (matplotlib writes it as the element's ``id``); the label has ``GID + "-label"``.
GID = "scale-bar"


def nice_length_um(span_um: float, fraction: float = 0.2) -> float:
    """Longest round length (1, 2 or 5 times a power of ten) up to a fraction of a span.

    Parameters
    ----------
    span_um
        Visible width of the panel, in µm.
    fraction
        Largest share of the width the bar may take.

    Returns
    -------
    float
        Bar length in µm, for example 500.0 for a 3,000 µm wide panel.

    Raises
    ------
    ValueError
        If ``span_um`` or ``fraction`` is not positive.
    """
    if not (span_um > 0 and fraction > 0):
        raise ValueError("span_um and fraction must be positive")
    target = span_um * fraction
    power = 10.0 ** np.floor(np.log10(target))
    # The largest of 5, 2 and 1 times the power that still fits; 1 always fits.
    for step in (5.0, 2.0, 1.0):
        if step * power <= target * (1 + 1e-9):
            return float(step * power)
    return float(power)  # not reached


def format_length(length_um: float) -> str:
    """Label for a bar length: µm below 1 mm, mm from 1 mm on.

    Parameters
    ----------
    length_um
        Bar length in µm.

    Returns
    -------
    str
        For example ``"200 µm"`` or ``"2 mm"``.
    """
    if length_um >= 1000:
        return f"{length_um / 1000:g} mm"
    return f"{length_um:g} µm"


def add_scale_bar(
    ax: plt.Axes,
    um_per_unit: float = 1.0,
    length_um: float | None = None,
    location: Literal["lower right", "lower left", "upper right", "upper left"] = "lower right",
    color: str = ON_LIGHT,
    fraction: float = 0.2,
    inset: float = 0.05,
    fontsize: float = 8,
) -> float:
    """Draw a scale bar with its length written above it, in a corner of a panel.

    Call this after everything else is drawn and the axis limits are set: the current
    limits are fixed here (so the bar cannot change them) and the bar is placed from them.

    Parameters
    ----------
    ax
        Axes whose x and y units have the same physical size (``set_aspect("equal")``).
    um_per_unit
        Micrometers per data unit: 1 for axes in µm, the pixel size in µm for an image
        drawn in pixels (``imshow`` without ``extent``).
    length_um
        Bar length in µm; by default the longest round length up to ``fraction`` of the
        panel width (see :func:`nice_length_um`).
    location
        Corner of the panel, as seen on the figure (independent of axis direction).
    color
        Bar and label color: :data:`ON_LIGHT` on the figure surface, :data:`ON_DARK` on
        images and dark backgrounds.
    fraction
        Largest share of the panel width for an automatic length.
    inset
        Distance from the panel edges, as a share of the panel width and height.
    fontsize
        Label size in points.

    Returns
    -------
    float
        The bar length in µm.

    Raises
    ------
    ValueError
        If ``um_per_unit`` is not positive or ``length_um`` does not fit in the panel.
    """
    if not um_per_unit > 0:
        raise ValueError("um_per_unit must be positive")
    # Fix the limits first: autoscaling would otherwise include the bar, and limits that
    # are computed later would move the panel away from where the bar was placed.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    width = abs(xlim[1] - xlim[0])  # data units
    height = abs(ylim[1] - ylim[0])
    if length_um is None:
        length_um = nice_length_um(width * um_per_unit, fraction)
    length = length_um / um_per_unit  # data units
    if not 0 < length <= 0.9 * width:
        raise ValueError(
            f"a scale bar of {length_um:g} µm does not fit in a panel {width * um_per_unit:g} "
            "µm wide"
        )
    # Unit steps towards the right and the top of the panel, in data units: -1 on an
    # inverted axis.
    right = np.sign(xlim[1] - xlim[0])
    up = np.sign(ylim[1] - ylim[0])
    if location.endswith("right"):
        x1 = xlim[1] - right * inset * width
        x0 = x1 - right * length
    else:
        x0 = xlim[0] + right * inset * width
        x1 = x0 + right * length
    if location.startswith("lower"):
        y = ylim[0] + up * inset * height
    else:
        # Lower by a further 5% of the height, which leaves room for the label above.
        y = ylim[1] - up * (inset + 0.05) * height
    # A thin outline in the opposite tone keeps the bar and label readable where they lie
    # on bright cells in an image or on dense cells in a map. The outline is drawn with the
    # bar's butt caps, so it widens the bar but does not lengthen it.
    outline = "#000000" if color == ON_DARK else SURFACE
    line_halo = [patheffects.Stroke(linewidth=4.5, foreground=outline, alpha=0.6),
                 patheffects.Normal()]  # fmt: skip
    text_halo = [patheffects.withStroke(linewidth=2, foreground=outline, alpha=0.6)]
    # Butt caps: the line ends exactly at x0 and x1, so the drawn length is exact.
    (line,) = ax.plot([x0, x1], [y, y], color=color, linewidth=3, solid_capstyle="butt",
                      zorder=10, gid=GID, path_effects=line_halo)  # fmt: skip
    line.set_label("_scale_bar")  # leading underscore: never listed in a legend
    ax.annotate(
        format_length(length_um),
        xy=((x0 + x1) / 2, y),
        xytext=(0, 3),  # points above the bar
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color=color,
        zorder=10,
        gid=f"{GID}-label",
        path_effects=text_halo,
    )
    return float(length_um)
