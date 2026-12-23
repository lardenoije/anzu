import numpy as np
import pytest
import shapely

from anzu import geometry as g


def test_centroid_of_square():
    square = shapely.box(0, 0, 2, 2)
    np.testing.assert_allclose(g.polygon_centroids([square]), [[1, 1]])


def test_centroid_of_l_shape_is_area_weighted():
    # L-shape: a 2 × 2 square at the origin plus a 2 × 1 bar on its right (area 4 + 2 = 6).
    # Centroid x = (4 * 1 + 2 * 3) / 6 = 10 / 6; y = (4 * 1 + 2 * 0.5) / 6 = 5 / 6.
    shape = shapely.Polygon([(0, 0), (4, 0), (4, 1), (2, 1), (2, 2), (0, 2)])
    np.testing.assert_allclose(g.polygon_centroids([shape]), [[10 / 6, 5 / 6]])


def test_centroid_differs_from_vertex_mean_and_bbox_center():
    # Many vertices crowded on one side pull the vertex mean, not the centroid.
    angles = np.r_[np.linspace(0, np.pi / 2, 50), np.linspace(np.pi / 2, 2 * np.pi, 5)[1:-1]]
    shape = shapely.Polygon(np.column_stack([np.cos(angles), np.sin(angles)]) * 10 + [5, 7])
    centroid = g.polygon_centroids([shape])[0]
    coords = np.asarray(shape.exterior.coords)[:-1]
    assert np.linalg.norm(centroid - coords.mean(axis=0)) > 1
    np.testing.assert_allclose(centroid, [shape.centroid.x, shape.centroid.y])


def test_centroid_of_many_vertex_circle():
    circle = shapely.Point(3.5, -2.25).buffer(4, quad_segs=256)
    np.testing.assert_allclose(g.polygon_centroids([circle]), [[3.5, -2.25]], atol=1e-9)


def test_empty_geometry_gives_nan():
    out = g.polygon_centroids([shapely.Polygon(), shapely.box(0, 0, 1, 1)])
    assert np.isnan(out[0]).all() and (out[1] == 0.5).all()


def test_pixel_centers_follow_the_convention():
    np.testing.assert_array_equal(g.pixel_centers([0, 2], [0, 5]), [[0.5, 0.5], [5.5, 2.5]])


def test_reference_grid_matrix_maps_pixel_centers_to_um():
    m = g.scale_matrix(0.2125)
    np.testing.assert_allclose(g.apply_affine(m, [[0.5, 0.5]]), [[0.10625, 0.10625]])


@pytest.mark.parametrize(
    "matrix",
    [
        g.scale_matrix(0.5),
        np.array([[0.49, 0.02, 12.3], [-0.03, 0.51, -4.0], [0, 0, 1]]),  # rotation, shear, shift
    ],
)
def test_round_trip_um_to_px_and_back(matrix):
    rng = np.random.default_rng(0)
    xy_um = rng.uniform(0, 5000, (1000, 2))
    back = g.apply_affine(matrix, g.apply_affine(g.invert_affine(matrix), xy_um))
    np.testing.assert_allclose(back, xy_um, atol=1e-9)


def test_transform_geometries_moves_outlines():
    m = np.array([[2.0, 0, 10], [0, 2.0, -5], [0, 0, 1]])
    moved = g.transform_geometries(np.array([shapely.box(0, 0, 1, 1)]), m)[0]
    assert moved.bounds == (10, -5, 12, -3)


def test_image_footprint():
    footprint = g.image_footprint((100, 200), g.scale_matrix(0.5))
    assert footprint.bounds == (0, 0, 100, 50)


def test_read_affine_csv_formats(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("2,0,10\n0,2,20\n0,0,1\n")
    np.testing.assert_allclose(g.read_affine_csv(path, "um"), [[2, 0, 10], [0, 2, 20], [0, 0, 1]])
    # Xenium Explorer maps to reference pixels: multiply by the reference pixel size.
    xe = g.read_affine_csv(path, "xenium_explorer", reference_pixel_size_um=0.25)
    np.testing.assert_allclose(xe, [[0.5, 0, 2.5], [0, 0.5, 5], [0, 0, 1]])


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1,0\n0,1\n", "3 x 3"),
        ("1,0,0\n0,1,0\n1,0,1\n", "last row"),
        ("0,0,0\n0,0,0\n0,0,1\n", "singular"),
    ],
)
def test_read_affine_csv_rejects_invalid_matrices(tmp_path, text, message):
    path = tmp_path / "m.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        g.read_affine_csv(path)


def test_matrix_pixel_size():
    assert g.matrix_pixel_size(np.diag([0.5, 0.5, 1])) == pytest.approx(0.5)
