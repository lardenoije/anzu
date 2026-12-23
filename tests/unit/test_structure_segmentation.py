"""Segmentation of structures on synthetic arrays.

The synthetic section is drawn directly on the segmentation grid (0.85 µm pixels, 4
reference pixels of 0.2125 µm): tissue autofluorescence at 300 with noise, and objects
1000 brighter, each built to trigger one rule. With a fixed threshold halfway up the
objects' step, the smoothed edge crosses it at the true boundary, so areas can be compared
with the drawn shapes.
"""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage
from shapely.geometry import Point, Polygon, box
from skimage.filters import threshold_otsu, threshold_triangle

from anzu.config import StructureSettings
from anzu.structure_segmentation import (
    FILTER_REASONS,
    SENSITIVITY_FACTORS,
    background_window,
    candidate_thresholds,
    choose_threshold,
    corrected_stain,
    outline,
    outline_objects,
    per_object,
    rasterize_polygons,
    read_geojson,
    read_label_mask,
    resample_mask,
    segment_stain,
    stained_chunks,
    tissue_background,
    tissue_edge_distance,
    write_geojson,
    write_labels,
)
from anzu.structures import StructureMasks, mask_grid

REF_PX = 0.2125
REF_SHAPE = (2400, 2400)  # 510 µm
SEG = mask_grid(REF_PX, REF_SHAPE, 0.85)  # factor 4, 600 × 600
MASK = mask_grid(REF_PX, REF_SHAPE, 1.7)  # factor 8, 300 × 300
COARSE = mask_grid(REF_PX, REF_SHAPE, 6.8)  # factor 32, 75 × 75

#: Tissue: a disk of radius 240 µm centered on the section.
TISSUE_C, TISSUE_R = 255.0, 240.0
#: The stain was acquired left of this x (µm).
STAINED_TO_X = 430.0


#: Actions for a stain where size and shape tell structures from other objects (plaques).
BY_SHAPE = {"too_large": "censor", "elongated": "censor", "vessel_like": "censor"}


def _centers(grid):
    """Pixel centers (y, x) of a grid, in µm."""
    c = (np.arange(grid.shape[0]) + 0.5) * grid.pixel_um
    return np.meshgrid(c, c, indexing="ij")


def _disk(yy, xx, x, y, r):
    return (xx - x) ** 2 + (yy - y) ** 2 <= r**2


#: The objects drawn, in µm: name -> (mask function, what the rules should do with it).
def _objects(yy, xx):
    d = lambda x, y, r: _disk(yy, xx, x, y, r)  # noqa: E731
    small_hole = d(350, 150, 10) & ~d(350, 150, 2)  # 12.6 µm² hole: filled
    return {
        "plaque": d(150, 150, 8),
        "small_hole": small_hole,
        "ring": d(150, 350, 14) & ~d(150, 350, 9),  # 254 µm² lumen: stays open
        "speck": d(250, 250, 3),  # 28 µm²
        "fold": (np.abs(xx - 350) <= 40) & (np.abs(yy - 350) <= 2.5),  # 80 × 5 µm
        "edge": d(TISSUE_C, TISSUE_C - TISSUE_R + 4, 6),  # crosses the tissue edge
        "large": d(380, 250, 30),  # 2827 µm²
        "fragments": d(100, 250, 5) | d(111.5, 250, 5),  # 1.5 µm apart: joined
        "unstained": d(460, 255, 8),  # in tissue where the stain was not acquired
    }


@pytest.fixture(scope="module")
def section():
    """The stain on the segmentation grid and the stage 1 masks on the mask grid."""
    yy, xx = _centers(SEG)
    rng = np.random.default_rng(0)
    tissue = _disk(yy, xx, TISSUE_C, TISSUE_C, TISSUE_R)
    stain = np.where(tissue, 300 + rng.normal(0, 15, yy.shape), 50.0)
    objects = _objects(yy, xx)
    for mask in objects.values():
        stain[mask & tissue] += 1000
    my, mx = _centers(MASK)
    t = _disk(my, mx, TISSUE_C, TISSUE_C, TISSUE_R)
    stained = t & (mx < STAINED_TO_X)
    masks = StructureMasks("S", "plaques", MASK, t, stained, t & ~stained, t & ~stained)
    return stain.astype(np.float32), masks, objects


def _coarse(stain):
    """The stain binned onto the coarse grid (8 × 8 segmentation pixels)."""
    n = COARSE.shape[0]
    return stain.reshape(n, 8, n, 8).mean(axis=(1, 3))


def _segment(section, tmp_path, stain=None, **settings):
    tmp_path.mkdir(parents=True, exist_ok=True)
    image, masks, _ = section
    image = image if stain is None else stain
    s = StructureSettings(**{"threshold": 500.0, **settings})
    return segment_stain("S", "plaques", lambda y0, y1, x0, x1: image[y0:y1, x0:x1], SEG,
                         _coarse(image), COARSE, masks, s, tmp_path, tile_px=128)  # fmt: skip


def _row_at(table, x, y):
    """The object whose pixel centroid is nearest (x, y) µm."""
    d = (table["centroid_x_um"] - x) ** 2 + (table["centroid_y_um"] - y) ** 2
    return table.loc[d.idxmin()]


# ---- Grids, background and tiles ----------------------------------------------------------


def test_resample_mask_by_pixel_centers():
    rng = np.random.default_rng(1)
    mask = rng.random(MASK.shape) > 0.5
    # Mask pixels of 8 reference pixels onto pixels of 4: each becomes a 2 × 2 block.
    assert (resample_mask(mask, MASK, SEG) == np.kron(mask, np.ones((2, 2), bool))).all()
    # Onto pixels of 32: the coarse pixel's center (j + 0.5) × 32 lies in mask pixel 4j + 2.
    coarse = resample_mask(mask, MASK, COARSE)
    assert (coarse == mask[2::4, 2::4]).all()


def test_background_is_interpolated_with_centers_aligned():
    ramp = np.tile(np.arange(COARSE.shape[1], dtype=np.float32), (COARSE.shape[0], 1))
    window = background_window(ramp, COARSE, SEG, 0, 4, 0, SEG.shape[1])
    # Segmentation column k has its center at coarse index (k + 0.5) / 8 - 0.5, clamped.
    expected = np.clip((np.arange(SEG.shape[1]) + 0.5) / 8 - 0.5, 0, COARSE.shape[1] - 1)
    assert np.allclose(window, expected[None, :], atol=1e-5)


def test_background_ignores_what_lies_outside_the_stained_region():
    coarse = np.full((40, 40), 300.0)
    coarse[:, 30:] = 0.0  # the slide
    stained = np.zeros((40, 40), bool)
    stained[:, :30] = True
    background = tissue_background(coarse, stained, 6.8, 100.0)
    assert np.allclose(background, 300.0)  # the slide does not pull the edge down
    assert (tissue_background(coarse, stained, 6.8, 0.0) == 0).all()


def test_tiles_give_the_same_corrected_image(section, tmp_path):
    image, masks, _ = section
    background = tissue_background(_coarse(image), resample_mask(masks.stained, MASK, COARSE),
                                   COARSE.pixel_um, 100.0)  # fmt: skip
    reader = lambda y0, y1, x0, x1: image[y0:y1, x0:x1]  # noqa: E731
    tiled = corrected_stain(reader, SEG, background, COARSE, 1.0, tmp_path / "a.npy", tile_px=37)
    whole = corrected_stain(reader, SEG, background, COARSE, 1.0, tmp_path / "b.npy", 10_000)
    assert np.allclose(tiled, whole, atol=1e-3)


def test_tissue_edge_distance_tiled_and_capped(tmp_path):
    rng = np.random.default_rng(3)
    tissue = ndimage.binary_opening(rng.random((150, 170)) > 0.2, iterations=2)
    tissue[40:120, 60:140] = True
    tissue[:, :3] = True  # tissue cut by the image border: the border is an edge
    dist = tissue_edge_distance(tissue, 0.85, 10.0, tmp_path / "e.npy", tile_px=23)
    padded = np.pad(tissue, 1, constant_values=False)
    expected = np.minimum(ndimage.distance_transform_edt(padded)[1:-1, 1:-1] * 0.85, 10.0)
    assert np.allclose(dist, expected, atol=1e-4)
    assert dist[75, 0] == pytest.approx(0.85)


# ---- Threshold ----------------------------------------------------------------------------


@pytest.mark.parametrize("tile_px", [7, 64, 1000])
def test_thresholds_use_every_pixel_tile_by_tile(tile_px):
    # Noise and a long bright tail, as background-corrected stain looks.
    rng = np.random.default_rng(0)
    image = np.concatenate([rng.normal(0, 30, (300, 200)), rng.gamma(2, 300, (20, 200))])
    image = image.astype(np.float32)
    mask = rng.random(image.shape) > 0.3
    values = image[mask]
    found = candidate_thresholds(stained_chunks(image, mask, tile_px), mad_k=4)
    c = found.candidates
    # The same thresholds as skimage and numpy on all values at once, whatever the tiles.
    assert c["triangle"] == threshold_triangle(values, nbins=1024)
    assert c["otsu"] == threshold_otsu(values)
    median = np.median(values)
    mad = np.median(np.abs(values - median)) * 1.4826
    for k in (3, 4, 5, 8, 12):
        assert c[f"mad_{k:g}"] == pytest.approx(median + k * mad, abs=1e-4)
    assert found.n == values.size
    fractions = found.fraction_above(stained_chunks(image, mask, tile_px), [0.0, c["otsu"]])
    assert fractions == pytest.approx([(values > 0).mean(), (values > c["otsu"]).mean()])


def test_median_with_an_even_count_and_ties():
    image = np.array([[1, 2, 2, 7], [9, 9, 9, 3]], np.float32)
    mask = np.ones(image.shape, bool)
    c = candidate_thresholds(stained_chunks(image, mask, 1)).candidates
    median = 5.0  # mean of the middle values 3 and 7
    mad = np.median(np.abs(image - median)) * 1.4826
    assert c["mad_3"] == pytest.approx(median + 3 * mad)
    assert candidate_thresholds(stained_chunks(image, np.zeros_like(mask))) is None
    assert candidate_thresholds(stained_chunks(np.ones((3, 3), np.float32), mask[:, :3])) is None


def test_chosen_threshold():
    rng = np.random.default_rng(5)
    values = np.concatenate([rng.normal(0, 1, 200_000), rng.normal(20, 2, 4000)])
    image = values.astype(np.float32).reshape(1, -1)
    c = candidate_thresholds(stained_chunks(image, np.ones(image.shape, bool)), 4).candidates
    assert set(c) == {"triangle", "otsu", "mad_3", "mad_4", "mad_5", "mad_8", "mad_12"}
    # The bright 2% shift the median and MAD a little above those of the noise alone.
    assert c["mad_3"] == pytest.approx(3, rel=0.06) and c["mad_8"] == pytest.approx(8, rel=0.06)
    assert 1 < c["triangle"] < 20
    assert choose_threshold(c, StructureSettings()) == ("triangle", c["triangle"])
    assert choose_threshold(c, StructureSettings(threshold="mad", mad_k=4)) == ("mad_4", c["mad_4"])
    assert choose_threshold(c, StructureSettings(threshold=7)) == ("fixed", 7.0)


# ---- Segmentation and filters -------------------------------------------------------------


def test_every_rule_on_its_object(section, tmp_path):
    objects = _segment(section, tmp_path, flag_actions=BY_SHAPE)
    t = objects.table
    centers = {
        "plaque": (150, 150), "small_hole": (350, 150), "ring": (150, 350),
        "speck": (250, 250), "fold": (350, 350), "large": (380, 250),
        "fragments": (105.75, 250),
    }  # fmt: skip
    rows = {name: _row_at(t, *xy) for name, xy in centers.items()}
    assert rows["plaque"]["decision"] == "kept"
    assert rows["plaque"]["area_um2"] == pytest.approx(np.pi * 8**2, rel=0.08)
    assert rows["small_hole"]["decision"] == "kept" and rows["small_hole"]["hole_fraction"] == 0
    # Vessel-like rings censor here (vessel_like: censor).
    ring = rows["ring"]
    assert ring["decision"] == "vessel_like" and ring["vessel_like"]
    assert ring["role"] == "censoring" and not ring["kept"]
    assert ring["hole_fraction"] == pytest.approx(9**2 / 14**2, abs=0.05)
    assert rows["speck"]["decision"] == "below_min_area"
    assert rows["fold"]["decision"] == "elongated" and rows["fold"]["axis_ratio"] > 4
    assert rows["large"]["decision"] == "too_large"
    # The two halves are one object, kept.
    assert rows["fragments"]["decision"] == "kept"
    assert rows["fragments"]["area_um2"] == pytest.approx(2 * np.pi * 25, rel=0.15)
    # Crossing the tissue edge: removed (pixels outside the tissue are not segmented, the
    # inside part is within the margin).
    edge = _row_at(t, TISSUE_C, TISSUE_C - TISSUE_R + 4)
    assert "tissue_edge" in edge["decision"] and edge["edge_um"] <= 5
    # Roles from flag_actions: too large, elongated, tissue edge and vessel-like censor; small
    # specks are removed.
    roles = {name: r["role"] for name, r in rows.items()}
    assert roles == {"plaque": "kept", "small_hole": "kept", "ring": "censoring",
                     "speck": "removed", "fold": "censoring", "large": "censoring",
                     "fragments": "kept"}  # fmt: skip
    expected_edge = "censoring" if edge["decision"] == "tissue_edge" else "removed"
    assert edge["role"] == expected_edge
    assert (t["kept"] == (t["role"] == "kept")).all() and (t["curated"] == "").all()
    assert objects.summary["n_censoring"] == (t["role"] == "censoring").sum()
    # The censoring objects' pixels and outlines are kept for the censoring mask and maps.
    assert set(objects.censoring_outlines) == set(t.loc[t["role"] == "censoring", "label"])
    assert objects.censoring_pixels is not None and objects.censoring_pixels.any()
    assert not np.isin(objects.labels, list(objects.censoring_outlines)).any()
    # Nothing is found where the stain was not acquired.
    assert (t["centroid_x_um"] < STAINED_TO_X).all()
    # Only these objects: the noise stays below the threshold.
    assert len(t) == len(centers) + 1
    assert objects.summary["n_kept"] == 3 and objects.summary["n_vessel_like"] == 1
    for reason in FILTER_REASONS:
        assert objects.summary[f"n_{reason}"] == t["decision"].str.contains(reason).sum()


def test_defaults_only_leave_out_likely_artifacts(section, tmp_path):
    """Large, long and hollow objects are flagged but kept, whatever the stain."""
    objects = _segment(section, tmp_path)
    t = objects.table
    ring, fold, large = (_row_at(t, *xy) for xy in ((150, 350), (350, 350), (380, 250)))
    for row, flag in ((ring, "vessel_like"), (fold, "elongated"), (large, "too_large")):
        assert row["role"] == "kept" and row["decision"] == "kept" and row["flags"] == flag
    # The lumen stays open, so cells in it are not inside the structure.
    assert len(objects.outlines[ring["label"]].interiors) == 1
    # Artifacts in any stain: a speck is removed, and what touches the tissue edge censors.
    assert _row_at(t, 250, 250)["role"] == "removed"
    assert set(t.loc[t["role"] == "censoring", "flags"]) <= {"tissue_edge"}
    edge = _row_at(t, TISSUE_C, TISSUE_C - TISSUE_R + 4)
    assert edge["role"] != "kept"


@pytest.mark.parametrize(
    "actions", [{}, BY_SHAPE, {"too_large": "censor"}, {"tissue_edge": "keep"},
                {"below_min_area": "keep", "elongated": "remove"}],
)  # fmt: skip
def test_sensitivity_counts_follow_the_flag_actions(section, tmp_path, actions):
    """Every row counts what that threshold would keep with the same actions."""
    objects = _segment(section, tmp_path, flag_actions=actions)
    sens = objects.sensitivity.set_index("rule")
    assert sens.loc["fixed", "n_kept"] == objects.summary["n_kept"]
    assert sens.loc["fixed", "kept_mm2"] == pytest.approx(objects.summary["kept_mm2"])
    # A row of the table gives the same count as a run with that threshold.
    again = _segment(section, tmp_path / "x", flag_actions=actions, threshold=750.0)
    assert sens.loc["fixed x1.5", "n_kept"] == again.summary["n_kept"]


def test_solid_structures_need_a_wide_background(tmp_path, section):
    """The rule of thumb for background_um: more than twice the widest solid structure."""
    image, _, _ = section
    yy, xx = _centers(SEG)
    band = (np.abs(xx - 255) <= 40) & (np.abs(yy - 255) <= 150)  # 80 µm wide
    stain = np.where(_disk(yy, xx, TISSUE_C, TISSUE_C, TISSUE_R), 300.0, 50.0)
    stain = (stain + 1000 * band).astype(image.dtype)

    def found(width):
        objects = _segment(section, tmp_path / str(width), stain=stain, background_um=width)
        return (objects.labels > 0)[band].mean()

    assert found(100) < 0.7  # the inside counts as background
    assert found(200) > 0.98


def test_ids_labels_and_outlines(section, tmp_path):
    objects = _segment(section, tmp_path, flag_actions=BY_SHAPE)
    t = objects.table
    # Labels in raster order: the first object is the top-most (smallest y at its top row).
    assert list(t["label"]) == sorted(t["label"])
    assert t.sort_values("bbox_y0")["label"].iloc[0] == 1
    assert (t["structure_id"] == "S:plaques_" + t["label"].astype(str)).all()
    # The label image holds the kept objects only.
    kept = set(t.loc[t["kept"], "label"])
    assert set(np.unique(objects.labels)) - {0} == kept
    assert set(objects.outlines) == kept
    for row in t[t["kept"]].itertuples():
        geometry = objects.outlines[row.label]
        assert geometry.is_valid
        assert geometry.area == pytest.approx(row.area_um2, rel=0.03)
        assert geometry.centroid.x == pytest.approx(row.centroid_x_um, abs=0.5)
    ring = objects.censoring_outlines[_row_at(t, 150, 350)["label"]]  # vessel-like: censors
    assert len(ring.interiors) == 1  # the lumen stays a hole
    assert objects.summary["polygons_valid"]


def test_outline_lies_on_pixel_edges():
    labels = np.zeros((20, 20), np.int32)
    labels[5:9, 3:10] = 7  # rows 5 to 8, columns 3 to 9
    geometry = outline(labels, 7, (5, 3, 9, 10), 0.85)
    # Pixel edges: x from 3 to 10 pixels, y from 5 to 9 pixels; corners cut by 1/8 pixel.
    assert geometry.bounds == pytest.approx((3 * 0.85, 5 * 0.85, 10 * 0.85, 9 * 0.85))
    assert geometry.area == pytest.approx((28 - 4 / 8) * 0.85**2)


def test_background_correction_removes_a_slow_gradient(section, tmp_path):
    image, masks, _ = section
    _, xx = _centers(SEG)
    # Autofluorescence rising by 1500 across the section: far above the threshold of 500.
    graded = image + (1500 * xx / xx.max()).astype(np.float32) * resample_mask(
        masks.tissue, MASK, SEG
    )
    corrected = _segment(section, tmp_path, stain=graded, flag_actions=BY_SHAPE)
    assert corrected.summary["n_kept"] == 3  # as without the gradient (the ring censors)
    uncorrected = _segment(section, tmp_path / "raw", stain=graded, background_um=0,
                           flag_actions=BY_SHAPE)  # fmt: skip
    assert uncorrected.summary["n_kept"] < 3  # the bright side merges into one large object


def test_sensitivity_and_threshold_tables(section, tmp_path):
    objects = _segment(section, tmp_path, threshold="triangle")
    th = objects.thresholds
    assert th["used"].sum() == 1 and th.loc[th["used"], "rule"].item() == "triangle"
    sens = objects.sensitivity
    expected = list(th["rule"]) + [f"triangle x{f:g}" for f in SENSITIVITY_FACTORS]
    assert sorted(sens["rule"]) == sorted(expected)
    used = sens.set_index("rule").loc["triangle"]
    assert used["n_kept"] == objects.summary["n_kept"]
    assert used["threshold"] == pytest.approx(objects.summary["threshold"])
    # A fixed threshold is added to the table as its own rule.
    fixed = _segment(section, tmp_path / "f")
    assert fixed.thresholds["rule"].iloc[-1] == "fixed" and fixed.thresholds["used"].iloc[-1]


def test_empty_stained_region(section, tmp_path):
    image, masks, _ = section
    empty = StructureMasks("S", "plaques", MASK, masks.tissue, np.zeros_like(masks.tissue),
                           masks.tissue, masks.tissue)  # fmt: skip
    reader = lambda y0, y1, x0, x1: image[y0:y1, x0:x1]  # noqa: E731
    objects = segment_stain("S", "plaques", reader, SEG, _coarse(image), COARSE, empty,
                            StructureSettings(), tmp_path)  # fmt: skip
    assert objects.summary["n_objects"] == 0 and objects.summary["threshold_rule"] is None
    assert objects.thresholds.empty and not objects.labels.any()


def test_per_object_matches_scipy():
    rng = np.random.default_rng(6)
    labels, n = ndimage.label(rng.random((90, 110)) > 0.7)
    values = rng.normal(size=labels.shape)
    r = per_object(values, labels, n, tile_px=17)
    index = np.arange(1, n + 1)
    assert np.allclose(r.mean[1:], ndimage.mean(values, labels, index))
    assert np.allclose(r.minimum[1:], ndimage.minimum(values, labels, index))
    assert np.allclose(r.maximum[1:], ndimage.maximum(values, labels, index))


# ---- Ready-made outlines ------------------------------------------------------------------


def test_rasterize_by_pixel_centers_with_holes():
    grid = mask_grid(REF_PX, (400, 400), 0.85)  # 100 × 100 pixels of 0.85 µm
    square = box(8.5, 8.5, 17.0, 17.0)  # pixels 10 to 19: centers 9.35 to 17.0 µm are inside
    ring = Polygon([(40, 40), (60, 40), (60, 60), (40, 60)], [[(45, 45), (55, 45), (55, 55),
                                                              (45, 55)]])  # fmt: skip
    labels, n = rasterize_polygons([square, ring], grid)
    assert n == 2
    rows, cols = np.nonzero(labels == 1)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (10, 19, 10, 19)
    hole_center = int(50 / 0.85)
    assert labels[hole_center, hole_center] == 0 and labels[int(42 / 0.85), hole_center] == 2


def test_read_label_and_binary_masks(tmp_path):
    grid = mask_grid(REF_PX, (64, 64), 0.85)  # factor 4: 16 × 16
    mask = np.zeros((64, 64), np.uint16)
    mask[4:12, 4:12] = 9
    mask[30:40, 40:50] = 3
    tifffile.imwrite(tmp_path / "labels.tif", mask)
    labels, n = read_label_mask(tmp_path / "labels.tif", grid, tile_px=5)
    assert n == 9 and set(np.unique(labels)) == {0, 3, 9}
    assert (labels[1:3, 1:3] == 9).all()  # reference pixels 4 to 11 are pixels 1 and 2
    tifffile.imwrite(tmp_path / "binary.tif", (mask > 0).astype(np.uint8) * 255)
    labels, n = read_label_mask(tmp_path / "binary.tif", grid)
    assert n == 2 and labels[1, 1] == 1  # labeled in raster order


def test_ready_made_outlines_are_kept_and_checked(section, tmp_path):
    _, masks, _ = section
    inside = box(140, 140, 160, 160)
    across = box(TISSUE_C - 10, TISSUE_C - TISSUE_R - 10, TISSUE_C + 10, TISSUE_C - TISSUE_R + 10)
    tiny = box(200.4, 200.4, 200.8, 200.8)  # between pixel centers (200.175 and 201.025 µm)
    # A round outline wholly in the tissue: its area on the image, divided by its area, comes
    # out a rounding error below 1, which must not flag it as partly outside.
    round_ = Point(100.37, 300.11).buffer(9.1, quad_segs=37)
    path = tmp_path / "outlines.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": g.__geo_interface__}
        for g in (inside, across, tiny, round_)]}))  # fmt: skip
    objects = outline_objects("S", "vessels", "polygons", path, SEG, masks, StructureSettings(),
                              tmp_path)  # fmt: skip
    t = objects.table.set_index("label")
    assert (t["decision"] == "kept").all() and len(t) == 4
    assert t.loc[1, "tissue_fraction"] == 1 and 0 < t.loc[2, "tissue_fraction"] < 1
    assert t.loc[4, "tissue_fraction"] == 1
    assert t.loc[3, "area_um2"] == 0
    assert objects.summary["n_outside_tissue"] == 1
    # The outlines are the file's, not traced again.
    assert objects.outlines[1].equals(inside)


def test_files_round_trip(section, tmp_path):
    objects = _segment(section, tmp_path)
    path = write_geojson(tmp_path / "plaques.geojson", [objects])
    geometries = read_geojson(path)
    kept = objects.table[objects.table["kept"]]
    assert set(geometries) == set(kept["structure_id"])
    data = json.loads(path.read_text())
    assert {"structure_id", "sample_id", "area_um2", "pixel_area_um2", "vessel_like",
            "intensity_mean"} <= set(data["features"][0]["properties"])  # fmt: skip
    labels_path = write_labels(tmp_path / "labels.ome.tif", objects.labels, SEG.pixel_um)
    with tifffile.TiffFile(labels_path) as tif:
        assert (tif.series[0].asarray() == objects.labels).all()
        assert "0.85" in tif.ome_metadata
    assert isinstance(objects.table, pd.DataFrame)
