"""Tests of the rasterizer and the per-cell protein quantification, on synthetic data."""

import numpy as np
import pandas as pd
import pytest
import shapely
import tifffile

from anzu import synthetic
from anzu.cell_input import read_cells
from anzu.config import CellsConfig, ChannelsConfig, ProteinConfig, QuantifyConfig, SampleConfig
from anzu.geometry import rasterize_rings, rings_from_polygons, scale_matrix
from anzu.io.images import TiledImage
from anzu.io.protein import inspect_protein_image
from anzu.io.xenium import inspect_xenium, read_boundaries
from anzu.quantify import COMPARTMENTS, prepare_outlines, quantify_sample
from anzu.sources import OutlineSource
from anzu.synthetic import write_cell_outlines

CELL, NUCLEUS, CYTOPLASM = (COMPARTMENTS.index(c) for c in ("cell", "nucleus", "cytoplasm"))


# ---- Rasterizer ------------------------------------------------------------------------------


def random_polygons(n: int, size: int, seed: int) -> np.ndarray:
    """Random star-shaped polygons (they may overlap) inside a square of ``size`` pixels."""
    rng = np.random.default_rng(seed)
    polys = []
    for _ in range(n):
        center = rng.uniform(0, size, 2)
        k = rng.integers(4, 25)
        angles = np.sort(rng.uniform(0, 2 * np.pi, k))
        radii = rng.uniform(2, 15, k)
        polys.append(shapely.Polygon(np.c_[center[0] + radii * np.cos(angles),
                                           center[1] + radii * np.sin(angles)]))  # fmt: skip
    return np.array(polys, dtype=object)


def test_rasterizer_matches_reference_on_random_polygons():
    polys = random_polygons(300, 200, seed=4)
    xy, offsets = rings_from_polygons(polys)
    fast = rasterize_rings(xy, offsets, np.arange(1, len(polys) + 1), (200, 200))
    slow = synthetic.rasterize([np.asarray(p.exterior.coords) for p in polys], (200, 200))
    np.testing.assert_array_equal(fast, slow)


def test_pixel_center_rule_on_a_square():
    # The square [1, 3] × [1, 3] contains the centers of pixels (1, 1), (1, 2), (2, 1), (2, 2).
    square = np.array([[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]], dtype=float)
    labels = rasterize_rings(square, np.array([0, 5]), np.array([7]), (5, 5))
    expected = np.zeros((5, 5), dtype=np.int32)
    expected[1:3, 1:3] = 7
    np.testing.assert_array_equal(labels, expected)


def test_shared_edges_give_no_gaps_or_double_counts():
    # Two squares that share the edge x = 2.5 (through pixel centers): every pixel center on
    # that edge goes to exactly one of them.
    left = np.array([[0.5, 0.5], [2.5, 0.5], [2.5, 3.5], [0.5, 3.5]])
    right = np.array([[2.5, 0.5], [4.5, 0.5], [4.5, 3.5], [2.5, 3.5]])
    xy = np.vstack([left, right])
    a = rasterize_rings(xy, np.array([0, 4, 8]), np.array([1, 2]), (5, 6))
    one = rasterize_rings(left, np.array([0, 4]), np.array([1]), (5, 6))
    two = rasterize_rings(right, np.array([0, 4]), np.array([1]), (5, 6))
    assert not np.any((one > 0) & (two > 0))
    np.testing.assert_array_equal((a > 0), (one > 0) | (two > 0))


def test_open_and_closed_rings_and_clipping():
    ring = np.array([[-3.2, -2.1], [7.7, 0.4], [4.1, 9.3]])
    closed = np.vstack([ring, ring[:1]])
    a = rasterize_rings(ring, np.array([0, 3]), np.array([1]), (6, 6))
    b = rasterize_rings(closed, np.array([0, 4]), np.array([1]), (6, 6))
    np.testing.assert_array_equal(a, b)
    big = rasterize_rings(ring + 10, np.array([0, 3]), np.array([1]), (30, 30))
    np.testing.assert_array_equal(a, big[10:16, 10:16])  # clipping only removes pixels


def test_same_label_rings_make_a_hole():
    outer = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], dtype=float)
    inner = np.array([[3, 3], [7, 3], [7, 7], [3, 7]], dtype=float)
    labels = rasterize_rings(np.vstack([outer, inner]), np.array([0, 4, 8]), np.array([1, 1]),
                             (10, 10))  # fmt: skip
    assert labels[5, 5] == 0 and labels[1, 1] == 1
    assert (labels > 0).sum() == 100 - 16


def test_empty_input():
    labels = rasterize_rings(np.zeros((0, 2)), np.zeros(1, np.int64), np.zeros(0), (4, 4))
    assert labels.shape == (4, 4) and not labels.any()


# ---- Quantification ----------------------------------------------------------------------


def quantify(xenium, protein_path, channel_names, matrix=None, **settings):
    """Run the quantification of one synthetic section, serially unless asked otherwise."""
    info = inspect_xenium(xenium.path)
    ps = info.pixel_size_um
    matrix = scale_matrix(ps) if matrix is None else matrix
    image = TiledImage(protein_path, channel_names)
    outlines = prepare_outlines(
        read_boundaries(xenium.path, "cell"), read_boundaries(xenium.path, "nucleus"), matrix
    )
    settings = QuantifyConfig(**{"n_workers": 1, **settings})
    channels = [c for c in image.channel_names if c != "DAPI"] + ["DAPI"]
    return quantify_sample("A", outlines, image, channels, "DAPI", matrix, settings,
                           reference=TiledImage(info.morphology_image),
                           reference_pixel_um=ps)  # fmt: skip


@pytest.fixture(scope="module")
def result(xenium_section, protein_image):
    """Quantification of the standard synthetic section, with medians."""
    return quantify(xenium_section, protein_image.path, protein_image.channel_names, median=True)


def test_means_are_exact_per_compartment(result, protein_image):
    mean = result.stats["mean"]
    order = pd.Index(result.cell_ids)
    for name in protein_image.expected_cell_mean.columns:
        c = result.channels.index(name)
        expected_cell = protein_image.expected_cell_mean[name].reindex(order).to_numpy()
        np.testing.assert_allclose(mean[CELL, c], expected_cell, rtol=1e-9)
        nucleus = protein_image.values_nucleus[name].reindex(order).to_numpy()
        has = result.counts[NUCLEUS] > 0
        np.testing.assert_allclose(mean[NUCLEUS, c][has], nucleus[has], rtol=1e-9)
        cytoplasm = protein_image.values_cytoplasm[name].reindex(order).to_numpy()
        np.testing.assert_allclose(mean[CYTOPLASM, c], cytoplasm, rtol=1e-9)


def test_pixel_counts_match_reference_labels(result, xenium_section):
    cells = xenium_section.cell_labels
    nuclei = xenium_section.nucleus_labels
    n = len(result.cell_ids)
    np.testing.assert_array_equal(
        result.counts[CELL], np.bincount(cells.ravel(), minlength=n + 1)[1:]
    )
    # Cytoplasm is the cell minus its nucleus, pixel by pixel.
    cytoplasm = np.where(nuclei > 0, 0, cells)
    np.testing.assert_array_equal(
        result.counts[CYTOPLASM], np.bincount(cytoplasm.ravel(), minlength=n + 1)[1:]
    )
    np.testing.assert_array_equal(
        result.counts[CELL], result.counts[NUCLEUS] + result.counts[CYTOPLASM]
    )


def test_sd_and_median_match_direct_computation(result, xenium_section, protein_image):
    image = tifffile.imread(protein_image.path)  # small synthetic image: fine to load whole
    labels = xenium_section.cell_labels.ravel()
    inside = labels > 0
    for name in ("DAPI", "CD45"):
        values = image[protein_image.channel_names.index(name)].ravel()[inside].astype(float)
        frame = pd.DataFrame({"label": labels[inside], "v": values}).groupby("label")["v"]
        c = result.channels.index(name)
        np.testing.assert_allclose(result.stats["sd"][CELL, c], frame.std(ddof=0), atol=1e-6)
        np.testing.assert_allclose(result.stats["median"][CELL, c], frame.median())


def test_cells_without_nucleus(result):
    without = result.counts[NUCLEUS] == 0
    assert without.any()
    assert np.isnan(result.stats["mean"][NUCLEUS][:, without]).all()
    np.testing.assert_array_equal(
        result.stats["mean"][CYTOPLASM][:, without], result.stats["mean"][CELL][:, without]
    )
    assert result.summary["n_without_nucleus_pixels"] == int(without.sum())


def test_cells_from_a_file_without_nuclei_have_no_nucleus_values(
    xenium_section, protein_image, tmp_path
):
    """Outlines without nuclei (a protein-only sample): only whole cells are measured.

    The cells go the way the quantify step takes them: read and kept by the inspection
    (read_cells), then loaded through the sample's cell source, which has no nuclei.
    """
    px = xenium_section.pixel_size_um
    path = write_cell_outlines(xenium_section.layout, tmp_path / "cells.geojson", px,
                               nuclei=False)  # fmt: skip
    sample = SampleConfig(id="A", protein=ProteinConfig(image=protein_image.path),
                          cells=CellsConfig(polygons=path))  # fmt: skip
    info = inspect_protein_image(protein_image.path, ChannelsConfig())
    source = OutlineSource("A", read_cells(sample, info, tmp_path / "out"))
    with pytest.raises(FileNotFoundError):
        source.outlines("nucleus")  # the quantify step then passes no nuclei
    matrix = scale_matrix(px)  # the protein image is the frame
    outlines = prepare_outlines(source.outlines("cell"), None, matrix)
    channels = [c for c in protein_image.channel_names if c != "DAPI"] + ["DAPI"]
    r = quantify_sample("A", outlines, TiledImage(protein_image.path, protein_image.channel_names),
                        channels, "DAPI", matrix, QuantifyConfig(n_workers=1))  # fmt: skip
    assert len(r.cell_ids) == len(xenium_section.layout.cell_ids)
    assert (r.counts[NUCLEUS] == 0).all() and (r.counts[CELL] > 0).all()
    assert np.isnan(r.stats["mean"][NUCLEUS]).all()
    assert np.isfinite(r.stats["mean"][CELL]).all()
    np.testing.assert_array_equal(r.stats["mean"][CYTOPLASM], r.stats["mean"][CELL])
    # The table of tables/protein_mean.parquet: nucleus rows empty, whole cells filled in.
    table = r.table("mean")
    assert table.loc[table["compartment"] == "nucleus", channels].isna().all().all()
    assert table.loc[table["compartment"] == "cell", channels].notna().all().all()


def test_dapi_correlation_is_perfect_without_shift(result):
    assert np.nanmin(result.dapi_r) > 0.999
    assert result.summary["dapi_r_median"] == pytest.approx(1.0)


def test_dapi_correlation_drops_with_a_shift(xenium_section, tmp_path):
    shifted = synthetic.write_protein_image(xenium_section, tmp_path / "s.ome.tif",
                                            shift_px=(6.0, 6.0))  # fmt: skip
    r = quantify(xenium_section, shifted.path, shifted.channel_names)
    assert r.summary["dapi_r_median"] < 0.9


def test_tile_size_does_not_change_results(xenium_section, protein_image, result):
    small = quantify(xenium_section, protein_image.path, protein_image.channel_names,
                     tile_um=10, median=True)  # fmt: skip
    assert small.summary["n_tiles"] > 20
    np.testing.assert_array_equal(small.counts, result.counts)
    for stat in result.stats:
        np.testing.assert_array_equal(small.stats[stat], result.stats[stat])
    np.testing.assert_array_equal(small.dapi_r, result.dapi_r)


def test_parallel_workers_match_serial(xenium_section, protein_image, result):
    parallel = quantify(xenium_section, protein_image.path, protein_image.channel_names,
                        tile_um=10, median=True, n_workers=2)  # fmt: skip
    for stat in result.stats:
        np.testing.assert_array_equal(parallel.stats[stat], result.stats[stat])


def test_saturation_on_an_8_bit_image(xenium_section, tmp_path):
    image = synthetic.write_protein_image(xenium_section, tmp_path / "u8.ome.tif", dtype="uint8",
                                          saturate_channel="CD45")  # fmt: skip
    r = quantify(xenium_section, image.path, image.channel_names)
    data = tifffile.imread(image.path)[image.channel_names.index("CD45")]
    labels = xenium_section.cell_labels
    expected = np.bincount(labels.ravel(), weights=(data == 255).ravel(),
                           minlength=len(r.cell_ids) + 1)[1:] / r.counts[CELL]  # fmt: skip
    c = r.channels.index("CD45")
    np.testing.assert_allclose(r.stats["saturated"][CELL, c], expected)
    assert expected.max() == 1.0  # some cells are saturated throughout
    assert any(f.check == "saturation" and "CD45" in f.message for f in r.findings)
    assert not any(f.check == "saturation" and "CD3" in f.message for f in r.findings)


def test_transposed_and_shifted_image_gives_identical_results(
    xenium_section, protein_image, result, tmp_path
):
    # Store the image transposed and padded, and describe that with the placement matrix.
    # Pixel centers map exactly onto pixel centers, so every statistic must be identical.
    data = tifffile.imread(protein_image.path)
    pad_rows, pad_cols = 7, 3
    moved = np.pad(data.transpose(0, 2, 1), ((0, 0), (pad_rows, 0), (pad_cols, 0)))
    path = tmp_path / "moved.ome.tif"
    ps = xenium_section.pixel_size_um
    synthetic.write_ome_tiff(path, moved, protein_image.channel_names, ps)
    # New pixel (x', y') shows reference pixel (y' - pad_rows, x' - pad_cols).
    matrix = ps * np.array([[0, 1, -pad_rows], [1, 0, -pad_cols], [0, 0, 1 / ps]])
    r = quantify(xenium_section, path, protein_image.channel_names, matrix=matrix, median=True)
    np.testing.assert_array_equal(r.counts, result.counts)
    for stat in result.stats:
        np.testing.assert_allclose(r.stats[stat], result.stats[stat], rtol=1e-12)
    np.testing.assert_allclose(r.dapi_r, result.dapi_r, rtol=1e-9)


def test_half_resolution_image_agrees_with_full_resolution(
    xenium_section, protein_image, result, tmp_path
):
    # A protein image at half the resolution (2 × 2 averages), placed with a scale matrix,
    # is measured at its own resolution. Means agree within the blur that halving causes at
    # cell borders.
    data = tifffile.imread(protein_image.path).astype(float)
    c, h, w = data.shape
    half = data[:, : h // 2 * 2, : w // 2 * 2].reshape(c, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    path = tmp_path / "half.ome.tif"
    ps = xenium_section.pixel_size_um
    synthetic.write_ome_tiff(path, half.astype(np.uint16), protein_image.channel_names, 2 * ps)
    r = quantify(xenium_section, path, protein_image.channel_names, matrix=scale_matrix(2 * ps))
    ratio = r.counts[CELL] / result.counts[CELL]
    assert np.median(ratio) == pytest.approx(0.25, rel=0.05)
    for name in ("CD45", "PanCK", "Vimentin"):
        k = result.channels.index(name)
        rel = np.abs(r.stats["mean"][CELL, k] / result.stats["mean"][CELL, k] - 1)
        assert np.median(rel) < 0.03 and rel.max() < 0.15
    assert r.summary["dapi_r_median"] > 0.9


def test_cells_outside_the_image(xenium_section, protein_image, tmp_path):
    # A smaller image: only the part right of 45% of the width, so cells on the left fall
    # outside it and one column of cells is cut through.
    cut = int(0.45 * xenium_section.cell_labels.shape[1])
    data = tifffile.imread(protein_image.path)[:, :, cut:]
    path = tmp_path / "right.ome.tif"
    ps = xenium_section.pixel_size_um
    synthetic.write_ome_tiff(path, data, protein_image.channel_names, ps)
    matrix = np.array([[ps, 0, ps * cut], [0, ps, 0], [0, 0, 1]])
    r = quantify(xenium_section, path, protein_image.channel_names, matrix=matrix)
    full = np.bincount(xenium_section.cell_labels.ravel(), minlength=len(r.cell_ids) + 1)[1:]
    right = np.bincount(xenium_section.cell_labels[:, cut:].ravel(),
                        minlength=len(r.cell_ids) + 1)[1:]  # fmt: skip
    np.testing.assert_array_equal(r.counts[CELL], right)  # only pixels inside the image count
    outside = right == 0
    assert outside.any() and (right[~outside] < full[~outside]).any()
    assert np.isnan(r.stats["mean"][:, :, outside]).all()
    assert r.summary["n_outside_image"] == int(outside.sum())


def test_tables(result):
    mean = result.table("mean")
    n = len(result.cell_ids)
    assert len(mean) == 3 * n
    assert list(mean.columns[:4]) == ["cell_key", "sample_id", "cell_id", "compartment"]
    assert list(mean.columns[4:]) == result.channels
    assert (mean["cell_key"] == "A:" + mean["cell_id"]).all()
    assert list(mean["compartment"].cat.categories) == list(COMPARTMENTS)
    pixels = result.pixel_table()
    np.testing.assert_allclose(pixels["area_um2"], pixels["n_pixels"] * result.pixel_area_um2)


def test_xenium_protein_channel_leaves_out_zeros_and_subtracts_the_offset(
    xenium_section, protein_image, result, tmp_path
):
    # Make CD45 look like a Xenium Protein image: 10x's offset of 100 added to every pixel,
    # and 10% of the pixels set to 0 (pixels 10x could not correct for autofluorescence).
    data = tifffile.imread(protein_image.path)
    k = protein_image.channel_names.index("CD45")
    original = data[k].astype(np.float64)
    rng = np.random.default_rng(7)
    zero = rng.random(original.shape) < 0.1
    data[k] = np.where(zero, 0, np.clip(original + 100, 0, 65535)).astype(data.dtype)
    path = tmp_path / "xenium_protein.ome.tif"
    synthetic.write_ome_tiff(path, data, protein_image.channel_names, xenium_section.pixel_size_um)

    info = inspect_xenium(xenium_section.path)
    matrix = scale_matrix(info.pixel_size_um)
    outlines = prepare_outlines(
        read_boundaries(xenium_section.path, "cell"),
        read_boundaries(xenium_section.path, "nucleus"),
        matrix,
    )
    channels = list(result.channels)
    r = quantify_sample("A", outlines, TiledImage(path, protein_image.channel_names), channels,
                        "DAPI", matrix, QuantifyConfig(n_workers=1, median=True),
                        xenium_protein_channels=["CD45"])  # fmt: skip

    # Expected whole-cell mean: the original values over the pixels that are not zero.
    labels = xenium_section.cell_labels.ravel()
    kept = ~zero.ravel() & (labels > 0)
    n = len(r.cell_ids)
    sums = np.bincount(labels[kept], weights=original.ravel()[kept], minlength=n + 1)[1:]
    counts = np.bincount(labels[kept], minlength=n + 1)[1:]
    c = r.channels.index("CD45")
    np.testing.assert_allclose(r.stats["mean"][CELL, c], sums / counts, rtol=1e-9)
    # Other channels and the pixel counts (outline areas) are not affected.
    d = r.channels.index("CD3")
    np.testing.assert_allclose(r.stats["mean"][:, d], result.stats["mean"][:, d], rtol=1e-12)
    np.testing.assert_array_equal(r.counts, result.counts)
    assert r.summary["excluded_zero_fraction"]["CD45"] == pytest.approx(0.1, abs=0.01)
    assert any("Xenium Protein" in f.message for f in r.findings)
