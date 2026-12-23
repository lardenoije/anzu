"""Numbers behind the structures report on synthetic geometry.

The section is 510 µm square with the grids of a Xenium sample (0.85 µm segmentation
pixels, 1.7 µm mask pixels) and one disk-shaped structure of radius 20 µm at its center.
Cells sit on a regular grid, so their density is the same at every distance: the density
by distance must come out flat, and the band areas must equal the rings around the disk.
As in stage 3, distances are measured to the traced outline of the segmented disk (a
polygon through the pixel edges), not to the ideal circle it was painted from.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Point, box

from anzu.config import StructureSettings
from anzu.structure_distances import distance_to_mask
from anzu.structure_qc import (
    GALLERY_KEPT,
    band_labels,
    curve_end,
    density_by_distance,
    distance_kde,
    gallery_items,
    smooth_counts,
)
from anzu.structure_segmentation import (
    StructureObjects,
    largest_removed,
    outline,
    rasterize_polygons,
)
from anzu.structures import StructureMasks, mask_grid

REF_PX = 0.2125
SEG = mask_grid(REF_PX, (2400, 2400), 0.85)  # 600 × 600, 510 µm
MASK = mask_grid(REF_PX, (2400, 2400), 1.7)  # 300 × 300
CENTER, RADIUS = (255.0, 255.0), 20.0
SPACING = 2.0  # µm between cells: 250,000 per mm², dense enough that the lattice is smooth


def _disk_objects():
    labels, _ = rasterize_polygons([Point(CENTER).buffer(RADIUS, quad_segs=64)], SEG)
    return StructureObjects("S", "plaques", SEG, labels, pd.DataFrame(), {})


def _traced():
    """The disk's outline as stage 2 traces it (µm of the reference frame)."""
    labels = _disk_objects().labels
    rows, cols = np.nonzero(labels)
    bbox = (rows.min(), cols.min(), rows.max() + 1, cols.max() + 1)
    return outline(labels, 1, bbox, SEG.pixel_um)


def _masks(censor_from_x=None):
    x = (np.arange(MASK.shape[1]) + 0.5) * MASK.pixel_um
    censor = np.zeros(MASK.shape, bool)
    if censor_from_x is not None:
        censor[:, x >= censor_from_x] = True
    tissue = np.ones(MASK.shape, bool)
    return StructureMasks("S", "plaques", MASK, tissue, ~censor, censor, censor)


def _cells(masks):
    """Cells on a regular grid with their centroid distance to the disk and censoring."""
    c = np.arange(SPACING / 2, 510, SPACING)
    x, y = (a.ravel() for a in np.meshgrid(c, c))
    # Distance to the traced outline, 0 inside it (shapely's distance to a polygon).
    dist = shapely.distance(_traced(), shapely.points(x, y))
    to_censor = distance_to_mask(masks.censor, MASK.pixel_um, x, y)
    stained = masks.stained[(y / MASK.pixel_um).astype(int), (x / MASK.pixel_um).astype(int)]
    return pd.DataFrame({
        "cell_key": [f"S:{i}" for i in range(len(x))], "centroid_dist_um": dist,
        "dist_um": dist, "in_stained_region": stained,
        "censored": pd.array(to_censor < dist, dtype="boolean"),
    })  # fmt: skip


def test_smoothing_keeps_the_total_and_reflects_at_zero():
    counts = np.zeros(400)
    counts[:200] = 1.0  # flat from 0 to 100 µm
    smooth = smooth_counts(counts, 5.0)
    assert smooth.sum() == pytest.approx(counts.sum(), rel=1e-6)
    # Reflected at 0: a flat density stays flat up to the edge (no drop to half).
    assert smooth[0] == pytest.approx(1.0, rel=1e-3)
    values = np.r_[np.zeros(100), np.random.default_rng(0).uniform(0, 50, 900)]
    x, density = distance_kde(values, 2.0, 60.0)
    # The curve covers the positive values (90%); the zeros are the share at 0.
    assert (density.sum() * (x[1] - x[0])) == pytest.approx(0.9, abs=0.01)
    assert density[x < 40].mean() == pytest.approx(0.9 / 50, rel=0.1)


def test_curve_end():
    def curve(values):
        return pd.DataFrame({"distance_um": np.arange(len(values)) * 0.5 + 0.25,
                             "density_per_mm2": values})  # fmt: skip

    nan = np.nan
    assert curve_end(curve([1, 1, 1, nan, 1, nan])) == pytest.approx(1.25)
    assert curve_end(curve([nan, 1, 1, nan])) == pytest.approx(1.25)  # a gap at 0 is skipped
    assert curve_end(curve([1, 1, 1])) is None  # runs to the end
    assert np.isnan(curve_end(curve([nan, nan])))


def test_band_labels():
    assert band_labels([0, 10, 25]) == ["inside", "0-10", "10-25", ">25"]


def test_density_is_flat_for_evenly_spread_cells():
    masks = _masks()
    settings = StructureSettings(density_bands_um=[0, 10, 20, 50, 100], kde_bandwidth_um=3)
    result = density_by_distance(_disk_objects(), masks, _cells(masks), settings,
                                 Path(tempfile.mkdtemp()), tile_px=97)  # fmt: skip
    bands = result.bands.set_index("band")
    # Cell distances are measured to the traced outline of the segmented disk, so the band
    # areas must be the rings around that outline (its buffers), to within the pixels that
    # sit on a band edge.
    traced = _traced()
    for lo, hi in ((0, 10), (10, 20), (20, 50), (50, 100)):
        inner = traced.buffer(lo, quad_segs=64).area if lo else traced.area
        ring = (traced.buffer(hi, quad_segs=64).area - inner) / 1e6
        assert bands.loc[f"{lo}-{hi}", "area_mm2"] == pytest.approx(ring, rel=0.03)
    assert bands.loc["inside", "area_mm2"] == pytest.approx(np.pi * RADIUS**2 / 1e6, rel=0.03)
    # Every band, and the smooth curve, give the cells' density: 1 / spacing².
    expected = 1e6 / SPACING**2
    assert np.allclose(bands["density_per_mm2"], expected, rtol=0.05)
    curve = result.curve.dropna()
    assert len(curve) > 150
    assert np.allclose(curve["density_per_mm2"], expected, rtol=0.05)
    assert result.bands["relative_density"].between(0.95, 1.05).all()


def test_censored_tissue_and_cells_are_left_out_together():
    # Right of 300 µm the stain was not acquired: tissue closer to it than to the disk is
    # left out of the areas, as the censored cells are left out of the counts.
    masks = _masks(censor_from_x=300.0)
    settings = StructureSettings(density_bands_um=[0, 10, 20, 50, 100], kde_bandwidth_um=3)
    cells = _cells(masks)
    assert cells["censored"].sum() > 0
    result = density_by_distance(_disk_objects(), masks, cells, settings,
                                 Path(tempfile.mkdtemp()))  # fmt: skip
    bands = result.bands.set_index("band")
    full = np.pi * ((RADIUS + 100) ** 2 - (RADIUS + 50) ** 2) / 1e6
    assert bands.loc["50-100", "area_mm2"] < 0.9 * full
    assert np.allclose(bands["density_per_mm2"], 1e6 / SPACING**2, rtol=0.05)


@pytest.mark.parametrize("bandwidth", [5.0, 2.0])
def test_density_is_right_beyond_the_distance_limit_with_censored_tissue(bandwidth, tmp_path):
    """Far tissue counts like far cells: only where no censored tissue is closer.

    The distance map stops a little past the last band (500 µm plus four bandwidths).
    Tissue farther than that must still be compared with the censored tissue by its real
    distance. The two bandwidths put the limit at values that float32 rounds down (520.85)
    and up (508.85): the stored limit must be recognized either way.
    """
    # A section of 2000 × 1600 µm with a disk on the left and no stain right of 1800 µm, so
    # beyond 500 µm some tissue is closer to the disk and some closer to the censored part.
    shape = (round(1600 / REF_PX), round(2000 / REF_PX))
    seg, mask = mask_grid(REF_PX, shape, 0.85), mask_grid(REF_PX, shape, 1.7)
    disk = Point(400, 800).buffer(RADIUS, quad_segs=64)
    labels, _ = rasterize_polygons([disk], seg)
    objects = StructureObjects("S", "plaques", seg, labels, pd.DataFrame(), {})
    censor = np.zeros(mask.shape, bool)
    censor[:, (np.arange(mask.shape[1]) + 0.5) * mask.pixel_um >= 1800] = True
    masks = StructureMasks("S", "plaques", mask, np.ones(mask.shape, bool), ~censor, censor,
                           censor)  # fmt: skip
    # One cell per 10 × 10 µm: 10,000 per mm² everywhere. Cells have exact distances.
    x, y = (a.ravel() for a in np.meshgrid(np.arange(5, 2000, 10.0), np.arange(5, 1600, 10.0)))
    dist = shapely.distance(disk, shapely.points(x, y))
    cells = pd.DataFrame({
        "centroid_dist_um": dist, "in_stained_region": x < 1800,
        "censored": pd.array(distance_to_mask(censor, mask.pixel_um, x, y) < dist,
                             dtype="boolean"),
    })  # fmt: skip
    settings = StructureSettings(kde_bandwidth_um=bandwidth)  # default bands, to 500 µm
    result = density_by_distance(objects, masks, cells, settings, tmp_path)
    bands = result.bands.set_index("band")
    overall = bands["n_cells"].sum() / bands["area_mm2"].sum()
    assert overall == pytest.approx(10_000, rel=0.01)
    # A 25 µm band holds about 600 cells on a lattice, so its count is off by up to 7%.
    last = bands.loc[["425-450", "450-475", "475-500"]]
    assert np.allclose(last["density_per_mm2"], 10_000, rtol=0.1)
    assert np.allclose(last["relative_density"], 1, rtol=0.1)
    assert bands.loc[">500", "density_per_mm2"] == pytest.approx(10_000, rel=0.01)
    assert bands.loc[">500", "relative_density"] == pytest.approx(1, rel=0.01)
    far_curve = result.curve.query("distance_um > 300")["relative_density"]
    assert far_curve.notna().all() and far_curve.mean() == pytest.approx(1, rel=0.02)


def test_a_first_edge_above_zero_leaves_cells_and_tissue_out_together(tmp_path):
    """Between the structures and the first edge, cells and tissue are in no band."""
    masks, objects = _masks(), _disk_objects()
    settings = StructureSettings(density_bands_um=[20, 50, 100], kde_bandwidth_um=3)
    cells = _cells(masks)
    result = density_by_distance(objects, masks, cells, settings, tmp_path)
    dist = cells["centroid_dist_um"]
    assert result.n_cells_below_first_edge == ((dist > 0) & (dist < 20)).sum() > 0
    bands = result.bands.set_index("band")
    assert list(bands.index) == ["inside", "20-50", "50-100", ">100"]
    assert bands["n_cells"].sum() + result.n_cells_below_first_edge == len(cells)
    # The ring of tissue is left out too, so every density stays 1 / spacing².
    ring = (_traced().buffer(20, quad_segs=64).area - _traced().area) / 1e6
    assert bands["area_mm2"].sum() == pytest.approx(0.51**2 - ring, rel=1e-3)
    assert np.allclose(bands["density_per_mm2"], 1e6 / SPACING**2, rtol=0.05)
    assert np.allclose(bands["relative_density"], 1, rtol=0.05)

    # Cells exactly on an edge count once; a cell at the first edge is in the first band.
    on_edges = pd.DataFrame({"centroid_dist_um": [0, 0.1, 19.9, 20, 50, 100, 100.1],
                             "in_stained_region": True, "censored": False})  # fmt: skip
    result = density_by_distance(objects, masks, on_edges, settings, tmp_path)
    assert result.bands["n_cells"].tolist() == [1, 1, 2, 1]
    assert result.n_cells_below_first_edge == 2
    # A first edge of 0 leaves nothing out.
    settings = StructureSettings(density_bands_um=[0, 50, 100], kde_bandwidth_um=3)
    result = density_by_distance(objects, masks, on_edges, settings, tmp_path)
    assert result.bands["n_cells"].tolist() == [1, 3, 2, 1]
    assert result.n_cells_below_first_edge == 0


def test_no_structures_gives_no_density():
    empty = StructureObjects("S", "plaques", SEG, np.zeros(SEG.shape, np.int32),
                             pd.DataFrame(), {})  # fmt: skip
    masks = _masks()
    assert density_by_distance(empty, masks, _cells(masks), StructureSettings(),
                               Path(tempfile.mkdtemp())) is None  # fmt: skip


def _table(n_kept, removed):
    """An object table: n_kept kept (areas 100, 101, ...) and removed (decision, area)."""
    rows = [{"label": k + 1, "kept": True, "decision": "kept", "area_um2": 100.0 + k,
             "vessel_like": k < 2} for k in range(n_kept)]  # fmt: skip
    for k, (decision, area) in enumerate(removed):
        rows.append({"label": n_kept + k + 1, "kept": False, "decision": decision,
                     "area_um2": area, "vessel_like": False})  # fmt: skip
    table = pd.DataFrame(rows)
    table.insert(0, "structure_id", [f"S:plaques_{k}" for k in table["label"]])
    return table


def test_largest_removed_per_reason():
    table = _table(0, [("below_min_area", 10), ("below_min_area", 20), ("too_large", 3000),
                       ("below_min_area;tissue_edge", 30)])  # fmt: skip
    # Largest first per reason; an object removed for two reasons is listed once.
    assert largest_removed(table, 1) == [4, 3]
    assert largest_removed(table, 2) == [4, 2, 3]


def test_gallery_groups():
    table = _table(20, [("too_large", 3000), ("elongated", 40), ("too_large;elongated", 5000)])
    outlines = {k: box(k * 10, 0, k * 10 + 5, 5) for k in range(1, 21)}
    removed = {21: box(0, 50, 60, 110), 22: box(0, 200, 4, 220), 23: box(0, 300, 100, 310)}
    objects = StructureObjects("S", "plaques", SEG, np.zeros((1, 1), np.int32), table, outlines,
                               removed_outlines=removed)  # fmt: skip
    items = gallery_items(objects, seed=0)
    groups = pd.Series([i.group for i in items]).value_counts()
    assert groups["largest kept"] == GALLERY_KEPT and groups["random kept"] == GALLERY_KEPT
    assert groups["vessel-like"] == 2
    # The object removed for both reasons is shown once, under the first, with the other
    # reason in its caption.
    assert groups["removed: too large"] == 2 and groups["removed: elongated"] == 1
    both = [i for i in items if i.structure_id == "S:plaques_23"]
    assert len(both) == 1 and both[0].group == "removed: too large"
    assert both[0].caption.endswith("\nalso: elongated")
    largest = [i.structure_id for i in items if i.group == "largest kept"]
    assert largest[0] == "S:plaques_20"  # area 119
    random_ids = {i.structure_id for i in items if i.group == "random kept"}
    assert not random_ids & set(largest)
    assert random_ids == {i.structure_id for i in gallery_items(objects, seed=0)
                          if i.group == "random kept"}  # fmt: skip
    # Crops are square, at least 40 µm, and three times the structure (60 µm wide here).
    big = next(i for i in items if i.structure_id == "S:plaques_21")
    x0, y0, x1, y1 = big.window_um
    assert (x1 - x0) == pytest.approx(180) and (y1 - y0) == pytest.approx(180)
    small = next(i for i in items if i.group == "largest kept")
    assert small.window_um[2] - small.window_um[0] == pytest.approx(40)
