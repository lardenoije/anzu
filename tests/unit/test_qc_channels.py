"""Tests of the channel checks (seams, low signal, saturation, background, no-data regions)."""

import json

import numpy as np
import pytest
import tifffile

from anzu import synthetic
from anzu.config import ChannelQcConfig, ProteinSettingsConfig, QuantifyConfig, TissueConfig
from anzu.geometry import scale_matrix
from anzu.io.images import TiledImage
from anzu.io.xenium import inspect_xenium, read_boundaries
from anzu.qc import channels
from anzu.qc.channels import (
    background_map,
    check_channels,
    low_signal_threshold,
    seam_size,
)
from anzu.quantify import prepare_outlines, quantify_sample

#: Settings for the small synthetic sections: full resolution; blocks of two cell spacings
#: (the synthetic cells sit on a 12 µm grid, which smaller blocks would turn into a pattern
#: of straight lines), and a window shorter than the synthetic tiles.
SETTINGS = ChannelQcConfig(
    overview_um=0.25, seam_block_um=24.0, seam_window_um=100.0, n_sample_tiles=10
)


def run_checks(xenium, protein_path, channel_names, settings=SETTINGS, protein_settings=None,
               regions=None, xenium_protein=None):  # fmt: skip
    """Quantify a synthetic section, then run the channel checks on it.

    ``xenium_protein`` lists channels to treat as Xenium Protein images in both steps.
    """
    info = inspect_xenium(xenium.path)
    matrix = scale_matrix(info.pixel_size_um)
    image = TiledImage(protein_path, channel_names)
    outlines = prepare_outlines(
        read_boundaries(xenium.path, "cell"), read_boundaries(xenium.path, "nucleus"), matrix
    )
    quant = quantify_sample("A", outlines, image, channel_names, "DAPI", matrix,
                            QuantifyConfig(n_workers=1),
                            xenium_protein_channels=xenium_protein)  # fmt: skip
    means = quant.table("mean")
    means = means[means["compartment"] == "cell"].set_index("cell_id")
    return check_channels(
        "A", image, channel_names, matrix, TiledImage(info.morphology_image), info.pixel_size_um,
        means, None, settings, protein_settings or ProteinSettingsConfig(), 0.01, regions,
        xenium_protein_channels=xenium_protein,
    )  # fmt: skip


def flags(result) -> dict[str, str]:
    """Channel name to flags."""
    return dict(zip(result.table["channel"], result.table["flags"], strict=True))


def markers(found: dict[str, str]) -> dict[str, str]:
    """Flags of the marker channels only.

    The synthetic DAPI is left out of the seam checks: its nuclei sit on a regular grid and
    vary little in brightness between cells, so block averages change with how many nuclei
    fall in each block by more than the cell signal. Real tissue has no such grid.
    """
    return {k: v for k, v in found.items() if k != "DAPI"}


# ---- Building blocks -------------------------------------------------------------------------


def test_seam_size_finds_tile_steps_and_ignores_noise():
    rng = np.random.default_rng(0)
    noise = rng.normal(10, 1, (300, 300))
    valid = np.ones_like(noise, dtype=bool)
    # Tiles of 30 pixels, each with its own background: steps along 9 lines per axis.
    tiles = rng.uniform(0, 6, (10, 10)).repeat(30, axis=0).repeat(30, axis=1)
    assert seam_size(noise, valid, 30) < 0.5
    assert seam_size(noise + tiles, valid, 20) > 1.5
    assert seam_size((noise + tiles).T, valid, 20) > 1.5


def test_seam_size_ignores_edges_that_are_not_straight():
    # A diagonal edge between two regions: steps along any one row or column line vary in
    # position, so no line has a consistent step over its whole length.
    rows, cols = np.mgrid[0:200, 0:200]
    image = np.where(rows > cols, 13.0, 10.0) + np.random.default_rng(1).normal(0, 1, rows.shape)
    assert seam_size(image, np.ones_like(image, dtype=bool), 30) < 0.5


def test_seam_size_finds_stripes_on_part_of_the_section():
    # Four brighter columns of tiles, over the upper 40% of the section only.
    image = np.random.default_rng(2).normal(10, 1, (400, 400))
    valid = np.ones_like(image, dtype=bool)
    clean = seam_size(image, valid, 10)
    for x in (20, 100, 200, 300):
        image[:160, x : x + 30] += 4
    assert seam_size(image, valid, 10) > 1.5 > 0.4 > clean
    # The direction of the stripes does not matter.
    assert seam_size(image.T, valid, 10) == pytest.approx(seam_size(image, valid, 10))


def test_seam_size_does_not_depend_on_where_a_seam_falls_in_a_block():
    # A seam in the middle of a block gives that block an intermediate value.
    sizes = []
    for part in (0.0, 0.5):
        image = np.full((200, 200), 10.0)
        for x in range(20, 200, 40):
            image[:, x : x + 20] += 2
            image[:, x] = 10 + 2 * (1 - part)  # the block holding the left seam
            image[:, x + 19] = 10 + 2 * (1 - part)
        sizes.append(seam_size(image, np.ones_like(image, dtype=bool), 10))
    assert sizes == pytest.approx([2.0, 2.0])


def test_seam_size_ignores_gradual_staining():
    # A staining gradient that rises and falls across the section, without any sharp step.
    cols = np.arange(400)
    image = np.tile(20 * np.exp(-(((cols - 200) / 40) ** 2)), (400, 1))
    image = image + np.random.default_rng(3).normal(0, 1, image.shape)
    stepped = image.copy()
    for x in range(0, 400, 40):
        stepped[:, x : x + 20] += 2
    valid = np.ones_like(image, dtype=bool)
    assert seam_size(image, valid, 10) < 0.4 < 1.2 < seam_size(stepped, valid, 10)


def test_background_map_takes_block_means_of_valid_pixels():
    image = np.arange(36, dtype=float).reshape(6, 6)
    valid = np.ones_like(image, dtype=bool)
    valid[0, 0] = False
    values, usable = background_map(image, valid, 3, None)
    assert values.shape == (2, 2) and usable.all()
    assert values[1, 1] == pytest.approx(image[3:, 3:].mean())
    assert values[0, 0] == pytest.approx(image[:3, :3].ravel()[1:].mean())
    valid[:2, :] = False  # top-left block now mostly invalid
    _, usable = background_map(image, valid, 3, None)
    assert not usable[0, 0]


# ---- Flags on synthetic images --------------------------------------------------------------


@pytest.fixture(scope="module")
def tiled_section(tmp_path_factory):
    """A section of 50 × 50 cells (about 600 µm), large enough for many tile seams."""
    layout = synthetic.make_layout(n_rows=50, n_cols=50, seed=6)
    return synthetic.write_xenium(layout, tmp_path_factory.mktemp("xenium") / "tiled", seed=6)


def test_clean_image_has_no_flags(tiled_section, tmp_path):
    protein = synthetic.write_protein_image(tiled_section, tmp_path / "p.ome.tif", seed=6)
    result = run_checks(tiled_section, protein.path, protein.channel_names)
    assert set(markers(flags(result)).values()) == {"fine"}
    assert result.summary["no_data_fraction"] == 0


def test_tile_offsets_are_flagged_as_suspected_tiling(tiled_section, tmp_path):
    # Tiles of 600 pixels (about 130 µm) whose backgrounds differ by up to 1,000, in a channel
    # whose cells span about 1,000 intensity units. The offsets are large because the tiles
    # are only 5 blocks wide: seams are then so common that they raise the typical line too.
    # Real tiles are 25 blocks and more.
    protein = synthetic.write_protein_image(
        tiled_section, tmp_path / "p.ome.tif", seed=6,
        tile_offsets={"channel": "Ki67", "period_px": 600, "amplitude": 1000},
    )  # fmt: skip
    result = run_checks(tiled_section, protein.path, protein.channel_names)
    found = flags(result)
    assert "suspected tiling" in found["Ki67"]
    assert all(v == "fine" for k, v in markers(found).items() if k != "Ki67")
    assert any(f.check == "channels" and "Ki67" in f.message for f in result.findings)


def test_saturated_8_bit_channel(large_section, tmp_path):
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3,
                                            dtype="uint8", saturate_channel="CD45")  # fmt: skip
    result = run_checks(large_section, protein.path, protein.channel_names)
    row = result.table.set_index("channel").loc["CD45"]
    assert "saturated" in row["flags"]
    assert row["saturated_fraction_tissue"] > 0.01


def test_low_signal_channel(large_section, tmp_path):
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3,
                                            dtype="uint8")  # fmt: skip
    data = tifffile.imread(protein.path)
    rng = np.random.default_rng(1)
    k = protein.channel_names.index("CD3")
    data[k] = (rng.random(data[k].shape) < 0.01).astype(np.uint8)  # sparse ones, as in dim 8-bit
    path = tmp_path / "dim.ome.tif"
    synthetic.write_ome_tiff(path, data, protein.channel_names, large_section.pixel_size_um)
    result = run_checks(large_section, path, protein.channel_names)
    row = result.table.set_index("channel").loc["CD3"]
    assert "low-signal" in row["flags"]
    assert row["zero_fraction_tissue"] > 0.95 and row["n_levels_tissue"] == 2


def test_low_signal_threshold_depends_on_bit_depth():
    settings = ChannelQcConfig(low_signal_fraction_8bit=0.004, low_signal_fraction_16bit=0.0001)
    assert low_signal_threshold(np.dtype("uint8"), settings) == 0.004
    assert low_signal_threshold(np.dtype("uint16"), settings) == 0.0001
    assert low_signal_threshold(np.dtype("uint32"), settings) == 0.0001
    # Floating-point images: the range is the image's own 99.9th percentile, as full as 8-bit.
    assert low_signal_threshold(np.dtype("float32"), settings) == 0.004


def test_low_signal_in_a_16_bit_image(large_section, tmp_path):
    # Cell signals of 3 and 50 intensity levels in a 16-bit image: both are below the 8-bit
    # threshold (0.4% of 65535 is 262 levels), but only the first is below the 16-bit one
    # (0.01%, about 7 levels).
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3)
    data = tifffile.imread(protein.path)
    labels = large_section.cell_labels
    bright = (labels > 0) & (labels % 10 < 3)  # 30% of the cells: median dark, 99th bright
    for name, step in (("CD3", 3), ("CD45", 50)):
        k = protein.channel_names.index(name)
        data[k] = (200 + step * bright).astype(np.uint16)
    path = tmp_path / "steps.ome.tif"
    synthetic.write_ome_tiff(path, data, protein.channel_names, large_section.pixel_size_um)
    result = run_checks(large_section, path, protein.channel_names)
    found = flags(result)
    assert "low-signal" in found["CD3"]
    assert "low-signal" not in found["CD45"]
    assert result.summary["low_signal_fraction"] == SETTINGS.low_signal_fraction_16bit


def test_cropped_region_is_reported_as_no_data(large_section, tmp_path):
    h, w = large_section.cell_labels.shape
    protein = synthetic.write_protein_image(large_section, tmp_path / "p.ome.tif", seed=3,
                                            crop_px=(0, 0, h // 4, w))  # fmt: skip
    result = run_checks(large_section, protein.path, protein.channel_names)
    assert result.summary["no_data_fraction"] == pytest.approx(0.25, abs=0.05)
    assert any(f.check == "no_data" and f.level == "warn" for f in result.findings)


# ---- Background -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wide_margin_section(tmp_path_factory):
    """A section with a wide empty border, so there is background outside the tissue."""
    layout = synthetic.make_layout(n_rows=10, n_cols=10, margin_um=80, seed=5)
    return synthetic.write_xenium(layout, tmp_path_factory.mktemp("xenium") / "wide", seed=5)


def test_background_off_tissue(wide_margin_section, tmp_path):
    protein = synthetic.write_protein_image(wide_margin_section, tmp_path / "p.ome.tif",
                                            background=200, seed=5)  # fmt: skip
    result = run_checks(wide_margin_section, protein.path, protein.channel_names)
    table = result.table.set_index("channel")
    assert (table["background_method"] == "off_tissue").all()
    for name in ("CD45", "PanCK", "Ki67"):
        assert table.loc[name, "background"] == 200


def test_xenium_protein_background_leaves_out_zeros_and_the_offset(wide_margin_section, tmp_path):
    # CD45 as a Xenium Protein image: background 20 above 10x's offset of 100, and most pixels
    # outside the tissue set to 0 (more than in real data, so that counting them would move
    # the median).
    protein = synthetic.write_protein_image(wide_margin_section, tmp_path / "p.ome.tif",
                                            background=20, seed=5)  # fmt: skip
    data = tifffile.imread(protein.path)
    k = protein.channel_names.index("CD45")
    rng = np.random.default_rng(3)
    zero = rng.random(data[k].shape) < 0.6
    data[k] = np.where(zero, 0, data[k] + 100).astype(np.uint16)
    path = tmp_path / "xenium_protein.ome.tif"
    synthetic.write_ome_tiff(path, data, protein.channel_names, wide_margin_section.pixel_size_um)

    table = run_checks(wide_margin_section, path, protein.channel_names,
                       xenium_protein=["CD45"]).table.set_index("channel")  # fmt: skip
    assert table.loc["CD45", "background"] == 20
    # Read as an ordinary image, the zeros count as background.
    plain = run_checks(wide_margin_section, path, protein.channel_names).table.set_index("channel")
    assert plain.loc["CD45", "background"] == 0


def test_background_from_regions(wide_margin_section, tmp_path):
    protein = synthetic.write_protein_image(wide_margin_section, tmp_path / "p.ome.tif",
                                            background=150, seed=5)  # fmt: skip
    regions = tmp_path / "background.geojson"
    square = [[[5, 5], [60, 5], [60, 60], [5, 60], [5, 5]]]  # µm, inside the empty border
    regions.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": square}}]}))  # fmt: skip
    result = run_checks(wide_margin_section, protein.path, protein.channel_names,
                        protein_settings=ProteinSettingsConfig(background="regions"),
                        regions=regions)  # fmt: skip
    table = result.table.set_index("channel")
    assert (table["background_method"] == "regions").all()
    assert table.loc["CD45", "background"] == 150


def test_background_falls_back_without_free_area(xenium_section, protein_image):
    result = run_checks(xenium_section, protein_image.path, protein_image.channel_names)
    assert (result.table["background_method"] == "tissue_percentile").all()
    assert any(f.check == "background" for f in result.findings)


def test_a_straight_tissue_edge_is_not_a_seam(tmp_path, monkeypatch):
    """Bright tissue cut straight has no seam, although the mask reaches past it."""
    layout = synthetic.make_layout(n_rows=50, n_cols=50, margin_um=80, seed=4)
    section = synthetic.write_xenium(layout, tmp_path / "xenium", seed=4)
    protein = synthetic.write_protein_image(section, tmp_path / "p.ome.tif", seed=4)
    image = tifffile.imread(protein.path)
    cells = section.cell_labels > 0
    rows, cols = np.flatnonzero(cells.any(axis=1)), np.flatnonzero(cells.any(axis=0))
    inset = round(15 / section.pixel_size_um)  # the staining ends 15 µm within the mask
    bright = np.s_[rows[0] + inset : rows[-1] - inset, cols[0] + inset : cols[-1] - inset]
    image[protein.channel_names.index("Ki67")][bright] += 4000
    path = tmp_path / "bright.ome.tif"
    synthetic.write_ome_tiff(path, image, protein.channel_names, section.pixel_size_um)
    ratio = {}
    for margin in (0.0, channels.EDGE_MARGIN_UM):
        monkeypatch.setattr(channels, "EDGE_MARGIN_UM", margin)
        table = run_checks(section, path, protein.channel_names).table.set_index("channel")
        ratio[margin] = table.loc["Ki67", "seam_ratio"]
    assert ratio[0.0] > 0.5  # without the margin, the edge looks like a seam
    assert ratio[20.0] < 0.1


def test_tissue_warning_reaches_the_channel_checks(tiled_section, tmp_path):
    """The finding and the summary say how much of the cells' area counts as tissue."""
    protein = synthetic.write_protein_image(tiled_section, tmp_path / "p.ome.tif", seed=6)
    info = inspect_xenium(tiled_section.path)
    args = ("A", TiledImage(protein.path, protein.channel_names), protein.channel_names,
            scale_matrix(info.pixel_size_um), TiledImage(info.morphology_image),
            info.pixel_size_um, None, None, SETTINGS, ProteinSettingsConfig(), 0.01)  # fmt: skip
    cells = read_boundaries(tiled_section.path, "cell").geometry.centroid
    xy = np.column_stack([cells.x, cells.y])
    good = check_channels(*args, cell_xy_um=xy)
    assert good.summary["cell_area_covered"] > 0.95
    assert [f.level for f in good.findings if f.check == "tissue"] == ["pass"]
    strict = TissueConfig(min_cell_area_covered=1.0, close_um=0, keep_holes_below_um2=0)
    bad = check_channels(*args, cell_xy_um=xy, tissue_settings=strict)
    found = [f for f in bad.findings if f.check == "tissue"]
    assert [f.level for f in found] == ["warn"] and "structures.tissue.close_um" in found[0].message
