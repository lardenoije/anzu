"""The synthetic generators must produce data that real readers accept, with known answers."""

import numpy as np
import pandas as pd
import pytest
import shapely
import tifffile
from spatialdata_io import xenium

from anzu import synthetic

# ---- Xenium folder ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def sdata(xenium_section):
    """The synthetic folder as read by the real spatialdata-io Xenium reader."""
    return xenium(xenium_section.path)


def test_reader_finds_all_elements(sdata):
    assert set(sdata.images) == {"morphology_focus"}
    assert set(sdata.labels) == {"cell_labels", "nucleus_labels"}
    assert set(sdata.shapes) == {"cell_boundaries", "nucleus_boundaries"}
    assert set(sdata.points) == {"transcripts"}
    assert set(sdata.tables) == {"table"}


def test_reader_sees_the_same_cells(sdata, xenium_section):
    table = sdata["table"]
    assert list(table.obs["cell_id"]) == list(xenium_section.layout.cell_ids)
    assert list(sdata["cell_boundaries"].index) == list(xenium_section.layout.cell_ids)


def test_nucleus_boundaries_only_for_cells_with_a_nucleus(sdata, xenium_section):
    expected = [
        cid
        for cid, nucleus in zip(
            xenium_section.layout.cell_ids, xenium_section.layout.nucleus_polygons_um, strict=True
        )
        if nucleus is not None
    ]
    assert 0 < len(expected) < xenium_section.layout.n_cells  # the fixture has both kinds
    assert list(sdata["nucleus_boundaries"]["cell_id"]) == expected


def test_count_matrix_round_trips(sdata, xenium_section):
    table = sdata["table"]
    genes = list(table.var_names)  # the reader keeps only gene expression features
    read = pd.DataFrame(table.X.toarray(), index=table.obs["cell_id"], columns=genes)
    expected = xenium_section.counts[genes]
    np.testing.assert_array_equal(read.to_numpy(), expected.to_numpy())


def test_labels_and_image_match_the_truth(sdata, xenium_section):
    from spatialdata import get_pyramid_levels

    def level0(element):
        return np.asarray(get_pyramid_levels(element, n=0))

    np.testing.assert_array_equal(level0(sdata["cell_labels"]), xenium_section.cell_labels)
    np.testing.assert_array_equal(level0(sdata["nucleus_labels"]), xenium_section.nucleus_labels)
    np.testing.assert_array_equal(level0(sdata["morphology_focus"])[0], xenium_section.dapi)


def test_pixel_size_reaches_the_shape_transform(sdata, xenium_section):
    # The reader maps polygons from µm to the image's pixels with a scale of 1 / pixel size.
    from spatialdata.transformations import get_transformation

    scale = get_transformation(sdata["cell_boundaries"], "global").scale
    np.testing.assert_allclose(scale, 1 / xenium_section.pixel_size_um)


def test_cell_table_centroids_are_polygon_centroids(xenium_section):
    cells = pd.read_parquet(xenium_section.path / "cells.parquet")
    for (x, y), poly in zip(
        cells[["x_centroid", "y_centroid"]].to_numpy(),
        xenium_section.layout.cell_polygons_um,
        strict=True,
    ):
        centroid = shapely.Polygon(poly).centroid
        assert (x, y) == pytest.approx((centroid.x, centroid.y), abs=1e-9)


def test_transcripts_are_inside_their_cell(xenium_section):
    tx = pd.read_parquet(xenium_section.path / "transcripts.parquet")
    polygons = dict(
        zip(xenium_section.layout.cell_ids, xenium_section.layout.cell_polygons_um, strict=True)
    )
    assigned = tx[tx["cell_id"] != "UNASSIGNED"]
    for cell_id, group in assigned.groupby("cell_id"):
        poly = shapely.Polygon(polygons[str(cell_id)])
        assert shapely.contains_xy(poly, group["x_location"], group["y_location"]).all()


def test_two_sections_share_cell_ids(xenium_section, second_section):
    # Real Xenium runs reuse IDs, so anzu must never identify a cell by its ID alone.
    np.testing.assert_array_equal(xenium_section.layout.cell_ids, second_section.layout.cell_ids)


def test_xenium_ids_follow_the_xenium_encoding():
    from spatialdata_io.readers.xenium import cell_id_str_from_prefix_suffix_uint32

    ids = synthetic.xenium_cell_ids(5, dataset_suffix=3, first_prefix=70000)
    expected = cell_id_str_from_prefix_suffix_uint32(np.arange(70000, 70005), np.full(5, 3))
    np.testing.assert_array_equal(ids, expected)


# ---- Rasterization ---------------------------------------------------------------------


def test_rasterize_uses_pixel_centers():
    # A square from (1, 1) to (3, 3) in pixel units contains the centers (1.5, 1.5),
    # (2.5, 1.5), (1.5, 2.5) and (2.5, 2.5): pixels in rows 1-2 and columns 1-2.
    square = np.array([[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]], dtype=float)
    labels = synthetic.rasterize([square], (5, 5))
    expected = np.zeros((5, 5), np.uint32)
    expected[1:3, 1:3] = 1
    np.testing.assert_array_equal(labels, expected)


def test_rasterize_half_pixel_shift_changes_membership():
    # Shifting the square by +0.6 pixel in x moves the covered centers one column right.
    square = np.array([[1.6, 1], [3.6, 1], [3.6, 3], [1.6, 3], [1.6, 1]])
    labels = synthetic.rasterize([square], (5, 5))
    assert labels[1:3, 2:4].all() and not labels[:, 1].any()


# ---- Protein image ---------------------------------------------------------------------


def test_protein_ome_metadata(protein_image, xenium_section):
    with tifffile.TiffFile(protein_image.path) as tif:
        assert tif.is_ome
        series = tif.series[0]
        assert series.axes == "CYX"
        assert series.shape == (len(protein_image.channel_names), *xenium_section.image_shape)
        assert len(series.levels) > 1  # pyramidal
        assert tif.pages[0].is_tiled
        ome = tifffile.xml2dict(tif.ome_metadata)["OME"]["Image"]["Pixels"]
    names = [c["Name"] for c in ome["Channel"]]
    assert names == protein_image.channel_names
    assert ome["PhysicalSizeX"] == pytest.approx(xenium_section.pixel_size_um)


def test_protein_compartment_values_are_exact(protein_image, xenium_section):
    image = tifffile.imread(protein_image.path).astype(float)
    cell_index = xenium_section.cell_labels.astype(int) - 1
    nucleus = xenium_section.nucleus_labels > 0
    n = xenium_section.layout.n_cells
    for c, name in enumerate(protein_image.channel_names[1:], start=1):
        inside = cell_index >= 0
        sums = np.bincount(cell_index[inside], image[c][inside], minlength=n)
        counts = np.bincount(cell_index[inside], minlength=n)
        np.testing.assert_allclose(sums / counts, protein_image.expected_cell_mean[name])
        cyto = inside & ~nucleus
        cyto_mean = np.bincount(cell_index[cyto], image[c][cyto], n) / np.bincount(
            cell_index[cyto], minlength=n
        )
        np.testing.assert_allclose(cyto_mean, protein_image.values_cytoplasm[name])


def test_cells_without_nucleus_have_missing_nucleus_values(protein_image, xenium_section):
    without = np.array([p is None for p in xenium_section.layout.nucleus_polygons_um])
    assert protein_image.values_nucleus[without].isna().all().all()
    assert not protein_image.values_nucleus[~without].isna().any().any()


def test_integer_shift_moves_dapi(xenium_section, tmp_path):
    truth = synthetic.write_protein_image(xenium_section, tmp_path / "s.ome.tif", shift_px=(3, -2))
    dapi = tifffile.imread(truth.path)[0]
    np.testing.assert_array_equal(dapi, np.roll(xenium_section.dapi, (3, -2), axis=(0, 1)))


def test_artifacts(xenium_section, tmp_path):
    truth = synthetic.write_protein_image(
        xenium_section,
        tmp_path / "a.ome.tif",
        dtype="uint8",
        saturate_channel="PanCK",
        tiling={"channel": "CD45", "period_px": 128, "amplitude": 0.4},
        crop_px=(0, 0, 40, 60),
    )
    image = tifffile.imread(truth.path)
    names = truth.channel_names
    assert image.dtype == np.uint8
    assert (image[names.index("PanCK")] == 255).mean() > 0.05  # saturated
    assert (image[:, :40, :60] == 0).all()  # cropped region
    # Tiling: background pixels are dimmer at tile edges than at tile centers.
    cd45 = image[names.index("CD45")].astype(float)
    outside = xenium_section.cell_labels == 0
    rows, cols = np.indices(cd45.shape)
    edge = outside & ((rows % 128 < 4) | (cols % 128 < 4)) & (rows >= 40)
    center = outside & (np.abs(rows % 128 - 64) < 8) & (np.abs(cols % 128 - 64) < 8)
    assert cd45[edge].mean() < cd45[center].mean()
