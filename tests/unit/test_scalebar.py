"""Scale bars: round lengths, exact length in data units, placement on inverted axes."""

import numpy as np
import pandas as pd
import pytest

from anzu.config import FiguresConfig, render_template
from anzu.plots.integrate import plot_spatial
from anzu.plots.scalebar import GID, add_scale_bar, format_length, nice_length_um
from anzu.plots.style import plt


@pytest.mark.parametrize(
    ("span", "expected"),
    [(3000, 500), (1000, 200), (240, 20), (60, 10), (5, 1), (12_000, 2000)],
)
def test_nice_length_is_round_and_at_most_a_fifth(span, expected):
    assert nice_length_um(span) == expected
    assert nice_length_um(span) <= 0.2 * span


def test_format_length_switches_to_mm():
    assert format_length(200) == "200 µm"
    assert format_length(2000) == "2 mm"
    assert format_length(0.5) == "0.5 µm"


def _bar(ax):
    """The scale bar's line and label in an axes."""
    (line,) = [a for a in ax.lines if a.get_gid() == GID]
    (label,) = [t for t in ax.texts if t.get_gid() == f"{GID}-label"]
    return line, label


def test_bar_is_exact_and_lower_right_on_a_tissue_map():
    # A tissue map: µm axes, y pointing down (inverted), as in the report's maps.
    fig, ax = plt.subplots()
    rng = np.random.default_rng(0)
    ax.scatter(rng.uniform(0, 2000, 500), rng.uniform(0, 1000, 500), label="cells")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    length = add_scale_bar(ax)
    line, label = _bar(ax)
    x, y = line.get_xdata(), line.get_ydata()
    assert length == nice_length_um(xlim[1] - xlim[0])
    assert abs(x[1] - x[0]) == pytest.approx(length)
    # Lower right as seen on the figure: near the largest x and, because y is inverted,
    # near the largest y (ylim[0] is the bottom of the panel).
    assert max(x) == pytest.approx(xlim[1] - 0.05 * (xlim[1] - xlim[0]))
    assert y[0] == y[1] == pytest.approx(ylim[0] - 0.05 * (ylim[0] - ylim[1]))
    assert ylim[0] > ylim[1]
    assert label.get_text() == format_length(length)
    # The limits stay as they were, and the bar is not listed in a legend.
    assert ax.get_xlim() == xlim and ax.get_ylim() == ylim
    assert [t.get_text() for t in ax.legend().get_texts()] == ["cells"]
    plt.close(fig)


def test_bar_converts_pixels_with_the_pixel_size():
    # An image of 200 × 100 pixels of 0.5 µm: 100 µm wide, so a 20 µm bar of 40 pixels.
    fig, ax = plt.subplots()
    ax.imshow(np.zeros((100, 200)))
    length = add_scale_bar(ax, um_per_unit=0.5, location="upper left")
    line, _ = _bar(ax)
    x, y = line.get_xdata(), line.get_ydata()
    assert length == 20
    assert abs(x[1] - x[0]) == pytest.approx(40)
    # Upper left on an image (y down): close to the left edge and the top row.
    assert min(x) == pytest.approx(-0.5 + 0.05 * 200)
    assert y[0] < 50
    plt.close(fig)


def test_bar_that_does_not_fit_is_refused():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    with pytest.raises(ValueError, match="does not fit"):
        add_scale_bar(ax, length_um=95)
    with pytest.raises(ValueError, match="um_per_unit"):
        add_scale_bar(ax, um_per_unit=0)
    plt.close(fig)


def test_scale_bar_is_on_by_default_and_in_the_template():
    assert FiguresConfig().scale_bar is True
    assert "figures:" in render_template() and "scale_bar: true" in render_template()


@pytest.mark.parametrize("scale_bar", [True, False])
def test_spatial_figure_follows_the_setting(tmp_path, scale_bar):
    rng = np.random.default_rng(1)
    n = 400
    xy = rng.uniform(0, 1500, (n, 2))
    clusters = pd.Series(rng.choice(["0", "1"], n))
    samples = pd.Series(np.repeat(["A", "B"], n // 2))
    plot_spatial(clusters, xy, samples, tmp_path, scale_bar=scale_bar)
    svg = (tmp_path / "integration_spatial.svg").read_text()
    assert (f'id="{GID}"' in svg) == scale_bar
