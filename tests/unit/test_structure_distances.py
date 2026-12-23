"""Distances from cells to structures on synthetic geometry.

The section is 510 µm square with the grids of a Xenium sample: segmentation pixels of
0.85 µm (4 reference pixels of 0.2125 µm) and mask pixels of 1.7 µm. It has a plaque (a
disk of radius 10 µm at (100, 100)) and a vessel (a ring of radii 12 and 20 µm at
(300, 100)); the stain was acquired left of x = 400 µm, and the tissue right of it censors.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from scipy import ndimage
from shapely.geometry import Point, Polygon, box

from anzu.config import StructureSettings
from anzu.structure_distances import (
    DISTANCE_COLUMNS,
    cell_outlines,
    distance_to_mask,
    in_mask,
    measure_distances,
    polygon_distances,
    raster_distances,
    update_mudata,
    wide_distances,
)
from anzu.structure_segmentation import (
    StructureObjects,
    capped_distance,
    outline,
    rasterize_polygons,
)
from anzu.structures import StructureMasks, mask_grid

REF_PX = 0.2125
REF_SHAPE = (2400, 2400)  # 510 µm
SEG = mask_grid(REF_PX, REF_SHAPE, 0.85)  # 600 × 600
MASK = mask_grid(REF_PX, REF_SHAPE, 1.7)  # 300 × 300

#: The stain was acquired left of this x (µm); the tissue right of it censors.
STAINED_TO_X = 400.0

PLAQUE = Point(100, 100).buffer(10, quad_segs=256)
VESSEL = (
    Point(300, 100).buffer(20, quad_segs=256).difference(Point(300, 100).buffer(12, quad_segs=256))
)


def _cells(geoms, ids=None):
    """Cell outlines as the cell source gives them: a GeoDataFrame indexed by cell_id."""
    ids = ids or [f"c{i}" for i in range(len(geoms))]
    return gpd.GeoDataFrame(
        {"degenerate": [g.is_empty for g in geoms]},
        geometry=list(geoms),
        index=pd.Index(ids, name="cell_id"),
    )


def _objects(polygons=(PLAQUE, VESSEL)):
    """Structures as stage 2 leaves them: labels on the segmentation grid, traced outlines."""
    labels, _ = rasterize_polygons(list(polygons), SEG)
    outlines = {}
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        bbox = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
        outlines[k] = outline(labels, k, bbox, SEG.pixel_um)
    # The object table: the vessel keeps its flag (as with flag_actions vessel_like: keep).
    table = pd.DataFrame({"structure_id": [f"S:plaques_{k}" for k in outlines],
                          "label": list(outlines),
                          "area_um2": [float(g.area) for g in outlines.values()],
                          "flags": ["", "vessel_like"][: len(outlines)]})  # fmt: skip
    return StructureObjects("S", "plaques", SEG, labels, table, outlines)


def _masks():
    """Stage 1 masks: all tissue, stained left of 400 µm, censoring right of it."""
    x = (np.arange(MASK.shape[1]) + 0.5) * MASK.pixel_um
    right = np.broadcast_to(x >= STAINED_TO_X, MASK.shape).copy()
    tissue = np.ones(MASK.shape, bool)
    return StructureMasks("S", "plaques", MASK, tissue, ~right, right, right)


def test_polygon_distances_touching_inside_and_in_a_lumen():
    cells = cell_outlines("S", _cells([
        box(115, 98, 120, 102),   # 5 µm right of the plaque
        box(105, 95, 115, 105),   # overlaps the plaque
        box(98, 98, 102, 102),    # inside the plaque
        box(298, 98, 302, 102),   # in the vessel's lumen
        Polygon(),                # degenerate outline
    ]))  # fmt: skip
    dist, centroid, nearest = polygon_distances(cells, np.array([PLAQUE, VESSEL]))
    # The lumen cell's corner is 2√2 µm from the vessel's center, 12 - 2√2 from its wall.
    assert dist[:4] == pytest.approx([5, 0, 0, 12 - 2 * np.sqrt(2)], abs=0.01)
    # Centroids: 7.5 µm from the plaque, on its edge, inside it, and 12 µm from the wall.
    assert centroid[:4] == pytest.approx([7.5, 0, 0, 12], abs=0.01)
    assert nearest.tolist() == [0, 0, 0, 1, -1]
    assert np.isnan(dist[4]) and np.isnan(centroid[4])


def test_no_structures_gives_missing_distances():
    cells = cell_outlines("S", _cells([box(10, 10, 15, 15)]))
    dist, centroid, nearest = polygon_distances(cells, np.array([], dtype=object))
    assert np.isnan(dist).all() and np.isnan(centroid).all() and (nearest == -1).all()
    empty = StructureObjects("S", "plaques", SEG, np.zeros(SEG.shape, np.int32),
                             pd.DataFrame(), {})  # fmt: skip
    result = measure_distances(cells, empty, _masks(), StructureSettings(), _tmp())
    row = result.table.iloc[0]
    assert pd.isna(row["nearest"]) and pd.isna(row["censored"]) and np.isnan(row["dist_um"])
    assert result.summary["median_dist_um"] is None
    assert result.summary["raster_check_p99_um"] is None


def _tmp():
    """A fresh temporary folder (measure_distances writes a memory map there)."""
    import tempfile
    from pathlib import Path

    return Path(tempfile.mkdtemp())


def test_cell_outlines_keeps_first_duplicate_and_repairs_bowties():
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    cells = cell_outlines("S", _cells([box(0, 0, 5, 5), box(50, 50, 55, 55), bowtie],
                                      ["a", "a", "b"]))  # fmt: skip
    assert cells.cell_ids.tolist() == ["a", "b"]
    assert cells.centroids[0] == pytest.approx([2.5, 2.5])
    assert shapely.is_valid(cells.geoms).all()


def test_masks_are_read_at_the_pixel_that_holds_the_point():
    stained = _masks().stained
    p = MASK.pixel_um
    # The mask holds pixel centers left of 400 µm; test points a pixel away from that edge.
    x = np.array([10.0, STAINED_TO_X - 2, STAINED_TO_X + 2, np.nan, -5.0])
    y = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    assert in_mask(stained, p, x, y).tolist() == [True, True, False, False, False]
    # Distance to the censoring strip: to its edge at 400 µm, accurate to a mask pixel.
    d = distance_to_mask(_masks().censor, p, np.array([350.0, 450.0]), np.array([50.0, 50.0]))
    assert d[0] == pytest.approx(50, abs=p) and d[1] == 0
    assert np.isinf(distance_to_mask(np.zeros((4, 4), bool), p, np.array([1.0]),
                                     np.array([1.0])))  # fmt: skip


def test_capped_distance_outside_the_image():
    mask = np.ones((20, 20), bool)
    # Outside counts as False: the border is an edge, one pixel away.
    edge = capped_distance(mask, 1.0, 5.0, _tmp() / "a.npy", outside=False, tile_px=7)
    assert edge[0, 10] == 1 and edge[10, 10] == 5
    # Outside counts as True: nothing to measure to, so everything is at the cap.
    none = capped_distance(mask, 1.0, 5.0, _tmp() / "b.npy", outside=True, tile_px=7)
    assert (np.asarray(none) == 5).all()


def test_measure_distances_ids_region_and_censoring():
    geoms = [
        box(115, 98, 120, 102),   # near the plaque, stained, not censored
        box(380, 300, 386, 306),  # stained, but the strip is closer than any structure
        box(450, 300, 456, 306),  # in the censoring strip
        box(298, 98, 302, 102),   # in the vessel's lumen
    ]  # fmt: skip
    cells = cell_outlines("S", _cells(geoms))
    result = measure_distances(cells, _objects(), _masks(), StructureSettings(), _tmp(),
                               tile_px=97)  # fmt: skip
    t = result.table
    assert list(t.columns) == list(DISTANCE_COLUMNS)
    assert t["cell_key"].tolist() == ["S:c0", "S:c1", "S:c2", "S:c3"]
    assert t["nearest"].tolist() == ["S:plaques_1", "S:plaques_2", "S:plaques_2",
                                     "S:plaques_2"]  # fmt: skip
    assert t["in_stained_region"].tolist() == [True, True, False, True]
    assert t["censored"].tolist() == [False, True, True, False]
    # The nearest structure's area and flags, for filtering later.
    areas = _objects().table["area_um2"].tolist()
    assert t["nearest_area_um2"].tolist() == [areas[0], areas[1], areas[1], areas[1]]
    assert t["nearest_flags"].tolist() == ["", "vessel_like", "vessel_like", "vessel_like"]
    # Distance to the censoring strip at 400 µm: about 17 µm for the second cell's centroid,
    # 0 inside it; censored where it is below the centroid distance.
    assert t["censor_dist_um"].iloc[1] == pytest.approx(17, abs=MASK.pixel_um)
    assert t["censor_dist_um"].iloc[2] == 0
    assert ((t["censor_dist_um"] < t["centroid_dist_um"]) == t["censored"]).all()
    # The traced outlines follow the pixel edges: distances within a pixel of the drawn ones.
    assert t["dist_um"].iloc[0] == pytest.approx(5, abs=SEG.pixel_um)
    assert t["centroid_dist_um"].iloc[3] == pytest.approx(12, abs=SEG.pixel_um)
    s = result.summary
    assert (s["n_cells"], s["n_cells_in_stained_region"], s["n_cells_censored"]) == (4, 3, 1)
    # The median leaves out censored cells: the first and the lumen cell remain.
    assert s["median_dist_um"] == pytest.approx(np.median(t["dist_um"].iloc[[0, 3]]))


def test_raster_route_agrees_with_the_polygons_within_a_pixel():
    rng = np.random.default_rng(3)
    # Random cells (hexagons of radius 4 to 7 µm) over the left of the section, some
    # touching or inside the structures.
    centers = rng.uniform([20, 20], [390, 490], size=(400, 2))
    radii = rng.uniform(4, 7, size=400)
    geoms = [Point(c).buffer(r, quad_segs=2) for c, r in zip(centers, radii, strict=True)]
    cells = cell_outlines("S", _cells(geoms))
    objects = _objects()
    structures = np.array([objects.outlines[1], objects.outlines[2]])
    dist, centroid, _ = polygon_distances(cells, structures)
    cap = 100.0
    raster, raster_centroid = raster_distances(objects.labels, SEG.pixel_um, cells, dist,
                                               cap, _tmp(), tile_px=53)  # fmt: skip
    near = dist <= cap
    assert near.sum() > 50 and (dist == 0).sum() > 0
    assert np.isfinite(raster[near]).all()
    diff = np.abs(raster[near] - dist[near])
    assert diff.max() <= SEG.pixel_um and np.median(diff) < 0.3 * SEG.pixel_um
    # Beyond the cap the raster route gives nothing (it is computed up to the cap only).
    assert np.isnan(raster[dist > cap + SEG.pixel_um]).all()
    cnear = centroid <= cap
    cdiff = np.abs(raster_centroid[cnear] - centroid[cnear])
    assert cdiff.max() <= SEG.pixel_um


def test_wide_distances_one_column_set_per_name():
    def part(sample, name, n):
        return pd.DataFrame({
            "cell_key": [f"{sample}:{i}" for i in range(n)], "sample_id": sample,
            "cell_id": [str(i) for i in range(n)], "structure": name,
            "dist_um": np.arange(n, dtype=float), "centroid_dist_um": np.arange(n) + 1.0,
            "nearest": pd.array([f"{sample}:{name}_1"] * n, dtype="string"),
            "nearest_area_um2": 100.0, "nearest_flags": pd.array([""] * n, dtype="string"),
            "in_stained_region": True, "censor_dist_um": np.inf,
            "censored": pd.array([False] * n, dtype="boolean"),
            "raster_dist_um": np.nan, "raster_centroid_dist_um": np.nan,
        })  # fmt: skip

    long = pd.concat([part("A", "plaques", 3), part("A", "vessels", 3)], ignore_index=True)
    wide = wide_distances(long)
    assert wide.columns.tolist() == [
        f"{n}_{f}" for n in ("plaques", "vessels")
        for f in ("dist_um", "centroid_dist_um", "nearest", "nearest_area_um2", "nearest_flags",
                  "in_stained_region", "censor_dist_um", "censored")
    ]  # fmt: skip
    assert isinstance(wide["plaques_nearest"].dtype, pd.CategoricalDtype)
    assert isinstance(wide["plaques_nearest_flags"].dtype, pd.CategoricalDtype)
    # Cells of a sample without structures stay missing after the join, not False.
    cells = pd.DataFrame(index=pd.Index(["A:0", "B:0"], name="cell_key"))
    joined = cells.join(wide, how="left")
    assert joined.loc["A:0", "plaques_in_stained_region"]
    assert pd.isna(joined.loc["B:0", "plaques_in_stained_region"])
    assert pd.isna(joined.loc["B:0", "plaques_censored"])


def _distance_rows(sample, name, n, dist):
    """A distances table for cells ``<sample>:0`` to ``<sample>:<n - 1>``."""
    return pd.DataFrame({
        "cell_key": [f"{sample}:{i}" for i in range(n)], "sample_id": sample,
        "cell_id": [str(i) for i in range(n)], "structure": name,
        "dist_um": np.full(n, dist), "centroid_dist_um": np.full(n, dist + 3),
        "nearest": pd.array([f"{sample}:{name}_1"] * n, dtype="string"),
        "nearest_area_um2": 100.0, "nearest_flags": pd.array([""] * n, dtype="string"),
        "in_stained_region": True, "censor_dist_um": np.inf,
        "censored": pd.array([False] * n, dtype="boolean"),
        "raster_dist_um": np.nan, "raster_centroid_dist_um": np.nan,
    })  # fmt: skip


def test_update_mudata_replaces_only_the_distance_columns(tmp_path):
    import anndata as ad
    import mudata as md

    from anzu.steps import write_mudata

    keys = ["A:0", "A:1", "B:0"]
    rna = ad.AnnData(np.zeros((3, 2), np.float32), obs=pd.DataFrame(index=keys))
    mdata = md.MuData({"rna": rna})
    mdata.obs["sample_id"] = ["A", "A", "B"]
    mdata.obs["leiden"] = pd.Categorical(["0", "1", "0"])
    path = tmp_path / "anzu.h5mu"
    write_mudata(mdata, path)

    # Nothing to write or remove: the file is left alone.
    before = path.stat().st_mtime_ns
    assert not update_mudata(path, None) and path.stat().st_mtime_ns == before
    assert not update_mudata(tmp_path / "missing.h5mu", _distance_rows("A", "plaques", 2, 4.0))

    assert update_mudata(path, _distance_rows("A", "plaques", 2, 4.0))
    obs = md.read_h5mu(path).obs
    assert obs["plaques_dist_um"].tolist()[:2] == [4.0, 4.0]
    assert pd.isna(obs.loc["B:0", "plaques_dist_um"])
    assert pd.isna(obs.loc["B:0", "plaques_censored"])
    assert obs["leiden"].tolist() == ["0", "1", "0"]  # other columns untouched
    assert obs.loc["A:0", "plaques_nearest"] == "A:plaques_1"

    # A later run with another name replaces every distance column.
    assert update_mudata(path, _distance_rows("A", "vessels", 2, 9.0))
    obs = md.read_h5mu(path).obs
    assert "plaques_dist_um" not in obs and obs["vessels_dist_um"].tolist()[:2] == [9.0, 9.0]
    # Removing every structure removes the columns.
    assert update_mudata(path, None)
    obs = md.read_h5mu(path).obs
    assert not any(c.startswith("vessels_") for c in obs.columns)
    assert list(obs.columns) == ["sample_id", "leiden"]


def _mudata_file(path, modalities, names=()):
    """An anzu.h5mu with distance columns of the given names in the shared table."""
    import anndata as ad
    import mudata as md

    from anzu.steps import write_mudata

    def obs(names):
        # Two columns that only look like distance columns: no structure has these names.
        table = pd.DataFrame({"bead_nearest": ["b1", "b2"], "probe_dist_um": [1.0, 2.0]},
                             index=["A:0", "A:1"])  # fmt: skip
        for name in names:
            table = table.join(wide_distances(_distance_rows("A", name, 2, 4.0)))
        return table

    mdata = md.MuData({m: ad.AnnData(np.zeros((2, 2), np.float32), obs=obs(()))
                       for m in modalities})  # fmt: skip
    mdata.obs = obs(names)
    write_mudata(mdata, path)


def _tables(path):
    """The columns of the shared table ("") and of each modality's table."""
    import mudata as md

    mdata = md.read_h5mu(path)
    return {"": list(mdata.obs)} | {m: list(a.obs) for m, a in mdata.mod.items()}


UNRELATED = ["bead_nearest", "probe_dist_um"]


def test_update_mudata_writes_the_distances_to_the_shared_table_only(tmp_path):
    path = tmp_path / "anzu.h5mu"
    _mudata_file(path, ("rna", "protein"), ("plaques", "spots"))
    table = _distance_rows("A", "vessels", 2, 9.0)
    assert update_mudata(path, table)
    tables = _tables(path)
    assert tables.pop("") == [*UNRELATED, *wide_distances(table).columns]
    assert tables == {"rna": UNRELATED, "protein": UNRELATED}


def test_an_interrupted_update_can_be_repeated(tmp_path, monkeypatch):
    import anndata.io

    path = tmp_path / "anzu.h5mu"
    _mudata_file(path, ("rna", "protein"), ("plaques",))
    before = _tables(path)
    write = anndata.io.write_elem

    def stop_after_writing(*args, **kwargs):
        write(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("anndata.io.write_elem", stop_after_writing)
        with pytest.raises(KeyboardInterrupt):
            update_mudata(path, None)
    import h5py
    from anndata.io import read_elem

    # The table did not change yet, and repeating the update finishes it.
    with h5py.File(path, "r") as f:
        assert list(read_elem(f["obs"])) == before[""]
        assert [key for key in f if "anzu_new" in key]
    assert update_mudata(path, None)
    assert _tables(path) == dict.fromkeys(before, UNRELATED)
    with h5py.File(path, "r") as f:
        assert not [key for key in f if "anzu_new" in key]


def _damage(path, how):
    """Damage an anzu.h5mu as an interrupted write or update leaves it."""
    import h5py

    content = path.read_bytes()
    if how == "truncated":
        path.write_bytes(content[: len(content) // 2])
    elif how == "overwritten":
        path.write_bytes(content[:560] + bytes(3000) + content[3560:])
    elif how == "empty":
        path.write_bytes(b"")
    else:
        with h5py.File(path, "r+") as f:
            if how == "only obs":
                for key in [k for k in f if k != "obs"]:
                    del f[key]
            elif how == "last modality missing":  # mod-order is written after the modalities
                del f["mod/protein"], f["mod"].attrs["mod-order"]
            elif how == "swap":  # between removing the old table and moving the new one
                f.move("obs", "obs_anzu_new")


@pytest.mark.parametrize(
    "how", ["truncated", "overwritten", "empty", "only obs", "last modality missing", "swap"]
)
def test_a_damaged_mudata_file_is_recognized_and_left_alone(tmp_path, how):
    from anzu.structure_distances import DamagedFileError, stored_distances

    path = tmp_path / "anzu.h5mu"
    _mudata_file(path, ("rna", "protein"), ("plaques",))
    _damage(path, how)
    content = path.read_bytes()
    with pytest.raises(DamagedFileError, match=r"anzu\.h5mu"):
        stored_distances(path)
    for table in (None, _distance_rows("A", "plaques", 2, 4.0)):
        with pytest.raises(DamagedFileError):
            update_mudata(path, table)
    assert path.read_bytes() == content


@pytest.mark.parametrize("error", [PermissionError(13, "denied"), BlockingIOError(35, "locked")])
def test_a_file_that_cannot_be_opened_is_not_called_damaged(tmp_path, monkeypatch, error):
    from anzu.structure_distances import stored_distances

    path = tmp_path / "anzu.h5mu"
    _mudata_file(path, ("rna",))

    def refuse(*args, **kwargs):
        raise error

    monkeypatch.setattr("h5py.File", refuse)
    with pytest.raises(type(error)):
        stored_distances(path)
    with pytest.raises(type(error)):
        update_mudata(path, None)
