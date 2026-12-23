"""Reading ready-made cell outlines: GeoJSON (QuPath and plain) and label images."""

import gzip
import json
import zipfile

import numpy as np
import pytest
import shapely
import tifffile

from anzu.config import CellsConfig
from anzu.geometry import rasterize_rings, rings_from_polygons
from anzu.io.cell_outlines import (
    assign_nuclei,
    iter_features,
    read_geojson_outlines,
    read_mask_outlines,
    read_outlines_for,
)
from anzu.io.xenium import read_boundaries
from anzu.synthetic import make_layout, write_cell_outlines

PX = 0.2125
SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]


def feature(coordinates, kind="Polygon", **extra):
    """One GeoJSON feature."""
    return {"type": "Feature", "geometry": {"type": kind, "coordinates": coordinates}, **extra}


def write(path, *features):
    """Write features as a FeatureCollection."""
    path.write_text(json.dumps({"type": "FeatureCollection", "features": list(features)}))
    return path


@pytest.fixture(scope="module")
def layout():
    return make_layout(n_rows=5, n_cols=5, fraction_without_nucleus=0.2, seed=4)


# ---- GeoJSON ------------------------------------------------------------------------------


def test_qupath_cells_match_the_layout_and_have_the_form_of_xenium_outlines(
    tmp_path, layout, xenium_section
):
    path = write_cell_outlines(layout, tmp_path / "cells.geojson", PX)
    result = read_geojson_outlines(path, PX)
    cells = result.cells
    assert list(cells.index) == list(layout.cell_ids) and result.ids_from_file
    assert not cells["degenerate"].any()
    for geom, truth in zip(cells.geometry, layout.cell_polygons_um, strict=True):
        # The file has two decimals of a pixel, so vertices are within 0.01 px.
        np.testing.assert_allclose(shapely.get_coordinates(geom), truth, atol=0.01 * PX)
    with_nucleus = [c for c, n in zip(layout.cell_ids, layout.nucleus_polygons_um, strict=True)
                    if n is not None]  # fmt: skip
    assert list(result.nuclei["cell_id"]) == with_nucleus
    assert "annotations" in result.notes[0]  # the region around the cells is no cell
    for kind, table in (("cell", cells), ("nucleus", result.nuclei)):
        xenium = read_boundaries(xenium_section.path, kind)
        assert set(table.columns) == set(xenium.columns) & {"cell_id", "degenerate", "geometry"}
        assert table.index.name == xenium.index.name


def test_compressed_files_and_lists_of_features_give_the_same_cells(tmp_path, layout):
    plain = write_cell_outlines(layout, tmp_path / "cells.geojson", PX)
    text = plain.read_text()
    with gzip.open(tmp_path / "cells.geojson.gz", "wt") as f:
        f.write(text)
    with zipfile.ZipFile(tmp_path / "cells.zip", "w") as archive:
        archive.writestr("cells.geojson", text)
    (tmp_path / "list.json").write_text(json.dumps(json.loads(text)["features"], indent=2))
    expected = read_geojson_outlines(plain, PX).cells
    for name in ("cells.geojson.gz", "cells.zip", "list.json"):
        cells = read_geojson_outlines(tmp_path / name, PX).cells
        assert list(cells.index) == list(expected.index), name
        assert shapely.equals(cells.geometry.to_numpy(), expected.geometry.to_numpy()).all()


def test_cells_are_preferred_over_detections_and_annotations(tmp_path):
    def kind(name, identifier):
        return feature([SQUARE], id=identifier, properties={"objectType": name})

    path = write(tmp_path / "a.geojson", kind("annotation", "a"), kind("detection", "d"),
                 kind("cell", "c"))  # fmt: skip
    assert list(read_geojson_outlines(path, 1).cells.index) == ["c"]
    path = write(tmp_path / "b.geojson", kind("annotation", "a"), kind("detection", "d"))
    assert list(read_geojson_outlines(path, 1).cells.index) == ["d"]
    path = write(tmp_path / "c.geojson", kind("annotation", "a"), kind("annotation", "b"))
    assert list(read_geojson_outlines(path, 1).cells.index) == ["a", "b"]


def test_ids_from_properties_or_numbers_in_file_order(tmp_path):
    path = write(tmp_path / "p.geojson", feature([SQUARE], properties={"cell_id": 7}))
    assert list(read_geojson_outlines(path, 1).cells.index) == ["7"]
    # QuPath before 0.4 wrote the same text as the ID of every object.
    old = [feature([SQUARE], id="PathCellObject", properties={}) for _ in range(3)]
    result = read_geojson_outlines(write(tmp_path / "old.geojson", *old), 1)
    assert list(result.cells.index) == ["1", "2", "3"] and not result.ids_from_file
    assert any("numbered in file order" in n for n in result.notes)


def test_cells_without_an_id_get_a_new_one_and_the_others_keep_theirs(tmp_path):
    cells = [feature([SQUARE], id="a"), feature([SQUARE]), feature([SQUARE], id="c")]
    result = read_geojson_outlines(write(tmp_path / "one.geojson", *cells), 1)
    assert list(result.cells.index) == list(result.cells["cell_id"]) == ["a", "no_id_1", "c"]
    assert result.ids_from_file
    assert result.notes == [
        "1 of 3 cells has no ID in the file and got a new one (no_id_1); the other cells keep "
        "theirs. The new IDs can change when the file is exported again"
    ]
    # Several, numbered in file order, also when the file's IDs are in a property.
    cells = [feature([SQUARE]), feature([SQUARE], properties={"cell_id": 7}), feature([SQUARE]),
             feature([SQUARE], id="d"), feature([SQUARE])]  # fmt: skip
    result = read_geojson_outlines(write(tmp_path / "more.geojson", *cells), 1)
    assert list(result.cells.index) == ["no_id_1", "7", "no_id_2", "d", "no_id_3"]
    assert result.notes == [
        "3 of 5 cells have no ID in the file and got new ones (first no_id_1, last no_id_3); "
        "the other cells keep theirs. The new IDs can change when the file is exported again"
    ]


def test_new_ids_skip_names_that_the_file_uses(tmp_path):
    # no_id_1 stands after the first cell without an ID, and no_id_3 belongs to an annotation.
    cells = [feature([SQUARE], properties={"objectType": "cell"}) for _ in range(3)]
    cells.insert(1, feature([SQUARE], id="no_id_1", properties={"objectType": "cell"}))
    region = feature([SQUARE], id="no_id_3", properties={"objectType": "annotation"})
    result = read_geojson_outlines(write(tmp_path / "c.geojson", *cells, region), 1)
    assert list(result.cells.index) == ["no_id_2", "no_id_1", "no_id_4", "no_id_5"]
    assert "3 of 4 cells" in result.notes[1] and "first no_id_2, last no_id_5" in result.notes[1]


@pytest.mark.parametrize("blank", ["", "  ", None, float("nan")])
def test_blank_ids_count_as_missing(tmp_path, blank):
    cells = [feature([SQUARE], id="a"), feature([SQUARE], id=blank),
             feature([SQUARE], properties={"cell_id": blank}),
             feature([SQUARE], id=blank, properties={"cell_id": "d"})]  # fmt: skip
    result = read_geojson_outlines(write(tmp_path / "some.geojson", *cells), 1)
    assert list(result.cells.index) == ["a", "no_id_1", "no_id_2", "d"]
    result = read_geojson_outlines(write(tmp_path / "all.geojson", *cells[1:3]), 1)
    assert list(result.cells.index) == ["1", "2"] and not result.ids_from_file


def test_files_with_all_ids_or_none_and_duplicates_are_read_as_before(tmp_path):
    # Texts such as "nan" or with spaces around them are IDs; 0 is one too.
    ids = ["b", 0, " a ", "nan", "b"]
    path = write(tmp_path / "all.geojson", *[feature([SQUARE], id=i) for i in ids])
    result = read_geojson_outlines(path, 1)
    assert list(result.cells.index) == ["b", "0", " a ", "nan", "b"]
    assert result.ids_from_file and result.notes == []
    result = read_geojson_outlines(
        write(tmp_path / "none.geojson", feature([SQUARE]), feature([SQUARE])), 1
    )
    assert list(result.cells.index) == ["1", "2"] and not result.ids_from_file
    assert result.notes == [
        "the file has no cell IDs, so the cells are numbered in file order; the numbers can "
        "change when the file is exported again"
    ]


def test_nuclei_have_the_id_of_their_cell_when_some_ids_are_missing(tmp_path):
    def cell(x, nucleus=True, **extra):
        def ring(a, b):
            return [[x + a, a], [x + b, a], [x + b, b], [x + a, b], [x + a, a]]

        if nucleus:
            extra["nucleusGeometry"] = {"type": "Polygon", "coordinates": [ring(4, 6)]}
        return feature([ring(0, 10)], **extra)

    cells = [cell(0, id="a"), cell(20), cell(40, nucleus=False), cell(60, id="d"), cell(80)]
    path = write(tmp_path / "cells.geojson", *cells)
    result = read_geojson_outlines(path, 1)
    assert list(result.cells.index) == ["a", "no_id_1", "no_id_2", "d", "no_id_3"]
    assert list(result.nuclei["cell_id"]) == ["a", "no_id_1", "d", "no_id_3"]
    # From a second file, in another order and with IDs of their own, which are not used.
    nuclei = write(tmp_path / "nuclei.geojson",
                   *[feature(cells[i]["nucleusGeometry"]["coordinates"], **extra)
                     for i, extra in ((4, {"id": "a"}), (1, {}), (0, {"id": "n"}))])  # fmt: skip
    config = CellsConfig(polygons=path, nucleus_polygons=nuclei, units="um")
    result = read_outlines_for(config, PX, (100, 100))
    assert list(result.nuclei["cell_id"]) == ["no_id_3", "no_id_1", "a"]
    owners = result.cells.geometry[result.nuclei["cell_id"]].to_numpy()
    assert shapely.contains(owners, result.nuclei.geometry.to_numpy()).all()


def test_unusual_geometries(tmp_path):
    small = [[20, 0], [21, 0], [21, 1], [20, 0]]
    crossing = [[0, 0], [10, 10], [10, 0], [0, 4], [0, 0]]
    line = [[0, 0], [5, 5], [10, 10], [0, 0]]
    path = write(
        tmp_path / "a.geojson",
        feature([[SQUARE], [small]], "MultiPolygon", id="parts"),
        feature([SQUARE, [[2, 2], [4, 2], [4, 4], [2, 2]]], id="hole"),
        feature([crossing], id="crossing"),
        feature([line], id="line"),
        feature([1, 2], "Point", id="point"),
    )
    cells = read_geojson_outlines(path, 0.5).cells
    assert list(cells.index) == ["parts", "hole", "crossing", "line"]  # a point is no outline
    assert cells.geometry["parts"].area == cells.geometry["hole"].area == 25  # in µm²
    assert cells.geometry["crossing"].is_valid and cells.geometry["crossing"].area > 0
    assert list(cells["degenerate"]) == [False, False, False, True]


def test_unreadable_files_say_why(tmp_path, layout):
    full = write_cell_outlines(layout, tmp_path / "cells.geojson", PX).read_text()
    cut = tmp_path / "cut.geojson"
    cut.write_text(full[: len(full) // 2])
    with pytest.raises(ValueError, match=r"cut\.geojson is not a readable GeoJSON file"):
        read_geojson_outlines(cut, PX)
    cut.write_text(full[: full.rindex("]")])  # ends after a complete feature
    with pytest.raises(ValueError, match="probably incomplete"):
        read_geojson_outlines(cut, PX)
    with pytest.raises(ValueError, match="no polygons"):
        read_geojson_outlines(write(tmp_path / "e.geojson"), PX)


def test_iter_features_reads_a_single_feature_and_a_bare_geometry():
    single = feature([SQUARE], id="a")
    assert list(iter_features(json.dumps(single))) == [single]
    assert next(iter_features(json.dumps(single["geometry"])))["geometry"] == single["geometry"]


# ---- Label images -------------------------------------------------------------------------


def test_mask_outlines_give_back_the_same_pixels(tmp_path, xenium_section):
    labels = xenium_section.cell_labels
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, labels, tile=(256, 256))
    ids, geoms, split = read_mask_outlines(path, PX, labels.shape)
    assert list(ids) == list(range(1, len(xenium_section.layout.cell_ids) + 1)) and split == 0
    np.testing.assert_allclose(shapely.area(geoms), np.bincount(labels.ravel())[1:] * PX**2)
    xy, offsets = rings_from_polygons(geoms)
    np.testing.assert_array_equal(
        rasterize_rings(xy / PX, offsets, ids.astype(np.int64), labels.shape), labels
    )


def test_mask_labels_in_several_strips_parts_and_holes(tmp_path, monkeypatch):
    monkeypatch.setattr("anzu.io.cell_outlines._STRIP_ROWS", 7)  # cells cross strips
    monkeypatch.setattr("anzu.io.cell_outlines._LABELS_PER_CHUNK", 2)
    labels = np.zeros((40, 30), np.uint16)
    labels[2:20, 0:10] = 500  # touches the left edge
    labels[2:20, 10:30] = 3  # touches 500 and the right edge
    labels[25:35, 5:15] = 9
    labels[28:30, 8:10] = 0  # a hole
    labels[38:40, 20:22] = 9  # a second, smaller part
    labels[0, 0] = 12  # one pixel
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, labels)
    ids, geoms, split = read_mask_outlines(path, 1.0, labels.shape)
    assert list(ids) == [3, 9, 12, 500] and split == 1
    assert list(shapely.area(geoms)) == [360, 100, 1, 180]
    assert geoms[3].bounds == (0, 2, 10, 20)  # x from columns, y from rows


def test_masks_that_cannot_be_used(tmp_path):
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, np.ones((20, 20), np.uint8))
    with pytest.raises(ValueError, match="every cell its own number"):
        read_mask_outlines(path, 1.0, (20, 20))
    with pytest.raises(ValueError, match="must be on the protein image's pixels"):
        read_mask_outlines(path, 1.0, (20, 30))
    tifffile.imwrite(path, np.ones((20, 20), np.float32))
    with pytest.raises(ValueError, match="whole numbers"):
        read_mask_outlines(path, 1.0, (20, 20))


# ---- Cells and nuclei together ---------------------------------------------------------------


def test_nuclei_from_a_second_file_go_to_the_cell_they_lie_in(tmp_path, layout):
    path = write_cell_outlines(layout, tmp_path / "cells.geojson", PX, nuclei=False)
    polygons = [p for p in layout.nucleus_polygons_um if p is not None]
    stray = np.array([[0, 0], [2, 0], [2, 2], [0, 0]], dtype=float)  # in the empty margin
    nuclei = write(tmp_path / "nuclei.geojson",
                   *[feature([(p / PX).tolist()]) for p in [*polygons[::-1], stray]])  # fmt: skip
    config = CellsConfig(polygons=path, nucleus_polygons=nuclei)
    result = read_outlines_for(config, PX, (100, 100))
    truth = [c for c, n in zip(layout.cell_ids, layout.nucleus_polygons_um, strict=True)
             if n is not None]  # fmt: skip
    assert list(result.nuclei["cell_id"]) == truth[::-1]
    assert any(f"1 of {len(truth) + 1} nuclei lie in no cell" in n for n in result.notes)
    # Units: the same file in µm.
    um = write(tmp_path / "um.geojson",
               *[feature([p.tolist()]) for p in layout.cell_polygons_um])  # fmt: skip
    in_um = read_outlines_for(CellsConfig(polygons=um, units="um"), PX, (100, 100)).cells
    areas = [shapely.area(t.geometry.to_numpy()) for t in (in_um, result.cells)]
    np.testing.assert_allclose(*areas, rtol=1e-2)


def test_nuclei_masks_with_their_own_numbers(tmp_path, xenium_section):
    cells, nuclei = tmp_path / "cells.tif", tmp_path / "nuclei.tif"
    tifffile.imwrite(cells, xenium_section.cell_labels)
    shuffled = np.where(xenium_section.nucleus_labels, 1000 - xenium_section.nucleus_labels, 0)
    tifffile.imwrite(nuclei, shuffled.astype(np.uint16))
    config = CellsConfig(mask=cells, nucleus_mask=nuclei)
    result = read_outlines_for(config, PX, xenium_section.image_shape)
    has = [p is not None for p in xenium_section.layout.nucleus_polygons_um]
    assert sorted(map(int, result.nuclei["cell_id"])) == list(np.flatnonzero(has) + 1)


def test_first_of_two_overlapping_cells_gets_the_nucleus(tmp_path):
    def cell(x, name):
        ring = [[x, 0], [x + 10, 0], [x + 10, 10], [x, 10], [x, 0]]
        return feature([ring], id=name)

    path = write(tmp_path / "c.geojson", cell(0, "a"), cell(5, "b"))
    cells = read_geojson_outlines(path, 1).cells
    nuclei = np.array(
        [shapely.box(6, 4, 8, 6), shapely.box(12, 4, 13, 6), shapely.box(30, 4, 31, 5)]
    )
    assert list(assign_nuclei(cells, nuclei)) == [0, 1, -1]


def test_missing_file_is_named(tmp_path):
    with pytest.raises(ValueError, match="file not found"):
        read_outlines_for(CellsConfig(polygons=tmp_path / "no.geojson"), PX, (10, 10))
