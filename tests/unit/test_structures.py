"""Structures, stage 1: configuration, reading onto the mask grid, masks.

Every image here is synthetic, with a known answer: tissue with holes of known size, a stain
that was not acquired on a strip of known width, and thin slivers that censoring drops.
"""

import numpy as np
import pytest
import tifffile
import yaml
from scipy import ndimage
from skimage.morphology import closing, disk

from anzu.config import ConfigError, StructureSettings, TissueConfig, load_config, render_template
from anzu.io.images import TiledImage
from anzu.structures import (
    build_masks,
    cell_covered_area,
    censor_mask,
    check_tissue,
    close_mask,
    mask_grid,
    read_binned,
    read_masks,
    read_on_grid,
    stained_region,
    tissue_mask,
    write_masks,
)
from anzu.synthetic import write_ome_tiff

# ---- Configuration ------------------------------------------------------------------------


def _config(tmp_path, structures, protein=True, settings=None):
    """Load a configuration with one sample and the given structure entries."""
    sample = {"id": "s1", "transcriptomics": {"path": "x1"}, "structures": structures}
    if protein:
        sample["protein"] = {"image": "p1.ome.tif"}
    data = {"project": "t", "output_dir": str(tmp_path / "out"), "samples": [sample]}
    if settings is not None:
        data["structures"] = settings
    path = tmp_path / "anzu.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path)


def test_each_kind_of_structure_source(tmp_path):
    entries = [
        {"name": "plaques", "image": "ab.ome.tif", "channel": "Abeta", "nuclear_channel": "DAPI"},
        {"name": "tangles", "channel": "pTau"},  # a channel of the protein image
        {"name": "vessels", "polygons": "vessels.geojson"},
        {"name": "lesions", "mask": "lesions.tif"},
        {"name": "fibers", "image": "f.tif", "channel": "MBP", "placement": "affine",
         "transform": "f.csv"},
    ]  # fmt: skip
    config = _config(tmp_path, entries)
    sources = [s.source for s in config.samples[0].structures]
    assert sources == ["image", "protein", "polygons", "mask", "image"]
    sample = config.samples[0]
    assert sample.has("rna", "structures") and sample.layers == ("structures",)
    # Paths are resolved against the configuration's folder, as for every input.
    assert config.samples[0].structures[0].image == tmp_path / "ab.ome.tif"
    # Names without settings use the defaults.
    assert config.structures.for_name("plaques") == StructureSettings()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"name": "p", "polygons": "a.geojson", "mask": "a.tif"}, "not both"),
        # Outlines with a stain are allowed (the stain gives the stained region), but stain
        # settings without the channel are not.
        ({"name": "p", "polygons": "a.geojson", "nuclear_channel": "DAPI"}, "need the channel"),
        ({"name": "p", "image": "a.tif"}, "give the channel"),
        ({"name": "p", "channel": "A", "placement": "affine"}, "leave out placement"),
        (
            {"name": "p", "image": "a.tif", "channel": "A", "placement": "affine"},
            "needs a transform",
        ),
        ({"name": "p", "image": "a.tif", "channel": "A", "transform": "t.csv"}, "only used with"),
        ({"name": "2p", "image": "a.tif", "channel": "A"}, "may contain only"),
        ({"name": "p-q", "image": "a.tif", "channel": "A"}, "may contain only"),
    ],
)
def test_structure_entries_are_checked(tmp_path, entry, message):
    with pytest.raises(ConfigError, match=message):
        _config(tmp_path, [entry])


def test_structure_names_are_unique_and_protein_channels_need_protein(tmp_path):
    entry = {"name": "p", "image": "a.tif", "channel": "A"}
    with pytest.raises(ConfigError, match="more than once"):
        _config(tmp_path, [entry, entry])
    with pytest.raises(ConfigError, match="this sample has none"):
        _config(tmp_path, [{"name": "p", "channel": "A"}], protein=False)


def test_structure_settings_by_name(tmp_path):
    config = _config(tmp_path, [], settings={"settings": {"plaques": {"stained_smooth_um": 4}},
                                             "tissue": {"pixel_um": 2.0}})  # fmt: skip
    assert config.structures.for_name("plaques").stained_smooth_um == 4
    assert config.structures.for_name("other").stained_smooth_um == 10
    assert config.structures.tissue.pixel_um == 2.0
    with pytest.raises(ConfigError, match="may contain only"):
        _config(tmp_path, [], settings={"settings": {"bad name": {}}})


def test_template_documents_structures_in_comments():
    text = render_template()
    # The structure entry and the settings per name appear as commented examples, so the
    # template stays valid without them and still documents every setting.
    assert "    structures: []\n    # For example:\n" in text
    assert "    #   - name: plaques\n" in text and "  #   plaques:\n" in text
    assert "#     unstained_max_level: 0.3\n" in text
    data = yaml.safe_load(text)
    assert data["samples"][0]["structures"] == [] and data["structures"]["settings"] == {}


# ---- Reading onto the mask grid -----------------------------------------------------------


def test_mask_grid_is_a_whole_number_of_reference_pixels():
    grid = mask_grid(0.2125, (1000, 801), 1.7)
    assert grid.factor == 8 and grid.pixel_um == pytest.approx(1.7)
    assert grid.shape == (125, 101)  # partial blocks at the edge count
    assert mask_grid(0.5, (10, 10), 0.1).factor == 1  # never finer than the reference


def _block_mean(image, factor, shape):
    """Reference binning: the mean of each factor × factor block, partial blocks included."""
    out = np.full(shape, np.nan)
    for i in range(shape[0]):
        for j in range(shape[1]):
            block = image[i * factor : (i + 1) * factor, j * factor : (j + 1) * factor]
            if block.size:
                out[i, j] = block.mean()
    return out


@pytest.mark.parametrize("factor", [4, 6, 8])
def test_read_binned_matches_block_means(tmp_path, factor):
    rng = np.random.default_rng(0)
    # Each pyramid level holds the block means of the level above, rounded to whole numbers
    # because the image is uint16; reading from a level is exact up to that rounding, which
    # adds up over levels (up to about 0.5 per halving).
    image = rng.integers(0, 4000, size=(2, 512, 512)).astype(np.uint16)
    path = tmp_path / "img.ome.tif"
    write_ome_tiff(path, image, ["DAPI", "Abeta"], 0.25, tile_px=128, min_level_px=64)
    tiled = TiledImage(path, ["DAPI", "Abeta"])
    assert tiled.n_levels > 2
    expected = _block_mean(image[1].astype(float), factor, (-(-512 // factor),) * 2)
    # Factor 6 uses the half-resolution level (2 divides 6, 4 does not); a small tile size
    # checks that the tiles are put together right.
    got = read_binned(tiled, 1, factor, tile_px=40)
    np.testing.assert_allclose(got, expected, atol=2.0)


def test_read_on_grid_resamples_an_affine_image(tmp_path):
    # A smooth stain on a 0.25 µm grid, and the same stain binned 4× into an image with
    # 1 µm pixels placed by a matrix: both read onto a 2 µm mask grid must agree.
    yy, xx = np.mgrid[0:800, 0:800] * 0.25
    stain = (1000 + 800 * np.sin(xx / 40) * np.cos(yy / 50)).astype(np.float32)
    fine = tmp_path / "fine.ome.tif"
    write_ome_tiff(fine, stain[None].astype(np.uint16), ["Abeta"], 0.25)
    coarse = tmp_path / "coarse.ome.tif"
    binned = stain.reshape(200, 4, 200, 4).mean(axis=(1, 3))
    write_ome_tiff(coarse, binned[None].astype(np.uint16), ["Abeta"], 1.0)
    grid = mask_grid(0.25, (800, 800), 2.0)
    on_grid = read_on_grid(TiledImage(fine), 0, np.diag([0.25, 0.25, 1]), grid, 0.25)
    affine = read_on_grid(TiledImage(coarse), 0, np.diag([1.0, 1.0, 1]), grid, 0.25)
    inner = (slice(2, -2), slice(2, -2))  # interpolation at the edge sees the zero outside
    np.testing.assert_allclose(affine[inner], on_grid[inner], rtol=0.01)
    # Mask pixels outside the image are 0 (not acquired).
    half = read_on_grid(TiledImage(coarse), 0, np.diag([1.0, 1.0, 1]),
                        mask_grid(0.25, (1600, 800), 2.0), 0.25)  # fmt: skip
    assert (half[110:] == 0).all() and (half[:95] > 0).all()


# ---- Masks --------------------------------------------------------------------------------


def _section(pixel_um=2.0):
    """A square of tissue (1000 µm) with a small and a large hole, and a speck outside it."""
    image = np.zeros((600, 600))
    image[50:550, 50:550] = 1000
    image[100:150, 100:150] = 0  # 100 × 100 µm = 10,000 µm²: kept as tissue
    image[300:450, 300:450] = 0  # 300 × 300 µm = 90,000 µm²: left out
    image[5:20, 5:20] = 1000  # 30 × 30 µm speck: removed
    return image, pixel_um


def test_tissue_keeps_small_holes_and_drops_large_holes_and_specks():
    image, px = _section()
    tissue = tissue_mask(image, px, TissueConfig())
    assert tissue[125, 125] and not tissue[375, 375] and not tissue[10, 10]
    expected = 500 * 500 - 150 * 150
    assert abs(int(tissue.sum()) - expected) < 0.03 * expected
    assert not tissue_mask(np.zeros((50, 50)), px, TissueConfig()).any()


def test_closing_equals_a_dilation_and_an_erosion_with_a_disk():
    rng = np.random.default_rng(0)
    mask = ndimage.gaussian_filter(rng.normal(size=(200, 220)), 3) > 0.08
    for radius in (1, 4, 9):
        # Including at the image border.
        assert (close_mask(mask, radius) == closing(mask, disk(radius))).all()
    assert (close_mask(mask, 0) == mask).all()


def test_sparse_nuclei_still_make_solid_tissue():
    """Nuclei 40 µm apart, as in human white matter, give tissue without holes."""
    px = 2.0
    image = np.full((500, 500), 100.0)
    image[100:400:20, 100:400:20] = 5000.0  # one nucleus every 40 µm
    image = ndimage.gaussian_filter(image, 1.5)
    image[200:260, 200:260] = 100.0  # a tear of 120 µm
    tissue = tissue_mask(image, px, TissueConfig(min_area_um2=1000, keep_holes_below_um2=0))
    inside = tissue[110:380, 110:380].copy()
    assert not tissue[225:235, 225:235].any()  # the tear stays open
    inside[70:170, 70:170] = True
    assert inside.all()


def _dim_section(level=2500.0):
    """Nuclei 60 µm apart on the left, 20 µm apart on the right; stain, pixel size, centroids."""
    px = 2.0
    image = np.full((500, 500), 100.0)
    xy = []
    for spacing, columns in ((30, range(60, 250, 30)), (10, range(260, 440, 10))):
        for j in columns:
            for i in range(60, 440, spacing):
                image[i, j] = level
                xy.append(((j + 0.5) * px, (i + 0.5) * px))
    return ndimage.gaussian_filter(image, 1.5), px, np.array(xy)


def test_sparse_tissue_warns_and_names_a_setting_that_works():
    dapi, px, xy = _dim_section()
    strict = TissueConfig(close_um=10)
    tissue = tissue_mask(dapi, px, strict)
    level, message, covered = check_tissue(dapi, tissue, px, xy, strict)
    assert level == "warn" and covered < 0.8
    assert "Set structures.tissue.close_um to 50 (now 10)" in message
    # Following the advice resolves the warning.
    advised = TissueConfig(close_um=50)
    level, message, covered = check_tissue(dapi, tissue_mask(dapi, px, advised), px, xy, advised)
    assert level == "pass" and covered > 0.9


def test_missing_stain_warns_that_the_setting_does_not_help():
    dapi, px, xy = _dim_section()
    dapi[:, :250] = 100.0  # no nuclear stain on half of the section, although it has cells
    level, message, covered = check_tissue(
        dapi, tissue_mask(dapi, px, TissueConfig()), px, xy, TissueConfig()
    )
    assert level == "warn" and covered < 0.7
    assert "still too little" in message and "nuclear channel" in message


def test_tissue_check_without_cells_says_nothing():
    dapi, px, _ = _dim_section()
    tissue = tissue_mask(dapi, px, TissueConfig())
    none = np.array([[np.nan, np.nan]])  # a cell without an outline has no centroid
    assert check_tissue(dapi, tissue, px, none, TissueConfig()) == ("pass", "", None)


def test_cell_covered_area_closes_gaps_but_not_tears():
    x, y = np.meshgrid(np.arange(100, 900, 20.0), np.arange(100, 900, 20.0))
    xy = np.column_stack([x.ravel(), y.ravel()])
    tear = (abs(xy[:, 0] - 500) < 150) & (abs(xy[:, 1] - 500) < 150)
    area = cell_covered_area(xy[~tear], 2.0, (500, 500))
    assert area[60:300, 60:150].all()
    assert not area[240:260, 240:260].any()  # the tear, 300 µm wide
    assert not area[:40].any() and not area[:, 460:].any()


def test_a_small_crop_keeps_its_largest_piece_of_tissue():
    image = np.full((200, 200), 100.0)
    image[50:90, 50:90] = 5000.0  # 80 × 80 µm, below min_area_um2
    image[150:155, 150:155] = 5000.0
    tissue = tissue_mask(image, 2.0, TissueConfig(close_um=5))
    assert tissue[70, 70] and not tissue[152, 152]


def _edge_um(mask, row, px):
    """x (µm) where the stained region ends on one row."""
    return (np.flatnonzero(mask[row]).max() + 1) * px


def test_stained_region_leaves_out_tissue_without_stain():
    image, px = _section()
    tissue = tissue_mask(image, px, TissueConfig())
    stain = np.where(tissue, 500.0, 0.0)
    stain[:, 450:] = 0  # not acquired from x = 900 µm
    region = stained_region(stain, tissue, px, StructureSettings())
    assert region.split and region.dim_level < 0.1 and region.background == 0
    # The edge is halfway up the smoothed step: at the true boundary, within a pixel.
    assert abs(_edge_um(region.mask, 200, px) - 900) <= px
    # A higher edge_level moves the edge into the stained tissue (more censoring).
    later = stained_region(stain, tissue, px, StructureSettings(edge_level=0.8))
    assert _edge_um(later.mask, 200, px) < 900 - 5


def test_tissue_not_acquired_looks_like_the_slide():
    # No zeros: the unacquired strip sits at the slide's background level (300) and acquired
    # tissue at 550. Their ratio (0.55) is not small; what tells them apart is that the dim
    # side matches the background off the tissue.
    image, px = _section()
    tissue = tissue_mask(image, px, TissueConfig())
    rng = np.random.default_rng(2)
    stain = 290 + rng.normal(0, 10, tissue.shape)
    stain[tissue] = 550 + rng.normal(0, 30, tissue.sum())
    stain[:, 450:] = 300 + rng.normal(0, 10, (600, 150))  # strip not acquired
    region = stained_region(stain, tissue, px, StructureSettings())
    assert region.background == pytest.approx(290, abs=5)
    assert region.split and region.dim_level < 0.1
    assert abs(_edge_um(region.mask, 200, px) - 900) <= px
    # The same section fully acquired, on the same background: not split.
    stain[:, 450:] = 290 + rng.normal(0, 10, (600, 150))
    stain[tissue] = 550 + rng.normal(0, 30, tissue.sum())
    region = stained_region(stain, tissue, px, StructureSettings())
    assert not region.split and region.dim_level > 0.8 and (region.mask == tissue).all()


def test_a_fully_stained_section_is_not_split():
    image, px = _section()
    tissue = tissue_mask(image, px, TissueConfig())
    rng = np.random.default_rng(1)
    for sd in (20, 100):  # noise only: the Otsu split is between similar intensities
        stain = np.where(tissue, 500 + rng.normal(0, sd, tissue.shape), 0.0)
        region = stained_region(stain, tissue, px, StructureSettings())
        assert not region.split and region.dim_level > 0.9
        assert (region.mask == tissue).all()


def test_a_small_bright_strip_is_not_the_stained_region():
    """A very bright edge does not turn the rest of a stained section into unstained tissue."""
    image, px = _section()
    tissue = tissue_mask(image, px, TissueConfig())
    stain = np.where(tissue, 930.0, 414.0)  # twice the slide: acquired everywhere
    top = np.flatnonzero(tissue.any(axis=1))[0]
    stain[top : top + 12][tissue[top : top + 12]] = 6000.0  # 24 µm strip along the edge
    region = stained_region(stain, tissue, px, StructureSettings())
    assert region.dim_level < 0.3 and region.bright_fraction < 0.1
    assert not region.split and (region.mask == tissue).all()
    # Asked for, the strip is taken as the stained region.
    region = stained_region(stain, tissue, px, StructureSettings(min_stained_fraction=0))
    assert region.split and 0 < region.mask.sum() < 0.1 * tissue.sum()


def test_censoring_drops_slivers_and_small_pieces():
    px = 2.0
    unstained = np.zeros((300, 300), bool)
    unstained[:, 250:] = True  # 100 µm wide strip: kept
    unstained[:, 0:3] = True  # 6 µm sliver along the edge: removed by the 10 µm opening
    unstained[100:130, 100:130] = True  # 60 × 60 µm = 3,600 µm² piece
    settings = StructureSettings(min_unstained_um2=5000)
    censor = censor_mask(unstained, px, settings)
    assert censor[:, 260].all() and not censor[:, 1].any() and not censor[115, 115]


def test_masks_and_their_file(tmp_path):
    image, px = _section()
    grid = mask_grid(0.25, (4800, 4800), px)
    tissue = tissue_mask(image, px, TissueConfig())
    stain = np.where(tissue, 500.0, 0.0)
    stain[:, 450:] = 0
    masks = build_masks("S1", "plaques", grid, tissue, stain, StructureSettings())
    x = masks.summary
    assert x["tissue_mm2"] == pytest.approx(tissue.sum() * 4e-6)
    assert x["stained_mm2"] + x["unstained_mm2"] == pytest.approx(x["tissue_mm2"])
    assert 0 < x["censor_mm2"] <= x["unstained_mm2"] and x["stain_split"]
    # Ready-made outlines have no stain: all tissue counts as stained.
    outlines = build_masks("S1", "vessels", grid, tissue, None, StructureSettings())
    assert outlines.summary["unstained_mm2"] == 0 and outlines.summary["stain_split"] is None
    path = write_masks(tmp_path / "m.ome.tif", masks)
    read, pixel_um = read_masks(path)
    assert pixel_um == pytest.approx(px)
    for name, mask in (("tissue", masks.tissue), ("stained_region", masks.stained),
                       ("unstained", masks.unstained), ("censor", masks.censor)):  # fmt: skip
        assert (read[name] == mask).all(), name


@pytest.mark.parametrize("shape", [(4, 20, 30), (6, 20, 30), (20, 30), (5, 30), (20, 30, 3)])
def test_a_mask_file_with_other_channels_gives_an_error(tmp_path, shape):
    """Reading the channels by their position would give wrong masks."""
    path = tmp_path / "A_plaques.ome.tif"
    tifffile.imwrite(path, np.zeros(shape, np.uint8), ome=True, photometric="minisblack",
                     metadata={"axes": "CYX"[-len(shape):], "PhysicalSizeX": 2.0})  # fmt: skip
    with pytest.raises(ValueError, match=r"A_plaques.ome.tif .* not the 5 channels") as err:
        read_masks(path)
    assert str(shape) in str(err.value)
