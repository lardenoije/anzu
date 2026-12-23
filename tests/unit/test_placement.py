import numpy as np
import pytest

from anzu.config import ChannelsConfig, ProteinConfig
from anzu.io.protein import inspect_protein_image
from anzu.io.xenium import inspect_xenium
from anzu.placement import ReferenceGrid, check_placement
from anzu.synthetic import write_ome_tiff


@pytest.fixture
def xenium_info(xenium_section):
    info = inspect_xenium(xenium_section.path)
    return ReferenceGrid("Xenium", tuple(info.image_shape), info.pixel_size_um)


def test_reference_grid_passes(xenium_info, protein_image):
    info = inspect_protein_image(protein_image.path, ChannelsConfig())
    result = check_placement("A", xenium_info, info, ProteinConfig(image=protein_image.path))
    assert result.ok and result.overlap_fraction == 1.0
    np.testing.assert_allclose(result.matrix, np.diag([xenium_info.pixel_size_um] * 2 + [1]))


def test_wrong_shape_is_refused(xenium_info, tmp_path):
    h, w = xenium_info.image_shape
    path = tmp_path / "small.ome.tif"
    write_ome_tiff(path, np.zeros((1, h - 1, w), np.uint16), ["DAPI"], xenium_info.pixel_size_um)
    info = inspect_protein_image(path, ChannelsConfig())
    result = check_placement("A", xenium_info, info, ProteinConfig(image=path))
    assert not result.ok
    assert "not on the reference grid" in result.findings[0].message


def test_wrong_pixel_size_is_refused(xenium_info, tmp_path):
    path = tmp_path / "ps.ome.tif"
    write_ome_tiff(path, np.zeros((1, *xenium_info.image_shape), np.uint16), ["DAPI"], 0.5)
    info = inspect_protein_image(path, ChannelsConfig())
    result = check_placement("A", xenium_info, info, ProteinConfig(image=path))
    assert not result.ok and "pixel size" in result.findings[0].message


def test_affine_placement_at_half_resolution(xenium_info, tmp_path):
    # A protein image at twice the Xenium pixel size, covering the same area.
    h, w = xenium_info.image_shape
    ps = 2 * xenium_info.pixel_size_um
    path = tmp_path / "half.ome.tif"
    write_ome_tiff(path, np.zeros((1, h // 2, w // 2), np.uint16), ["DAPI"], ps)
    csv = tmp_path / "m.csv"
    csv.write_text(f"{ps},0,0\n0,{ps},0\n0,0,1\n")
    info = inspect_protein_image(path, ChannelsConfig())
    settings = ProteinConfig(image=path, placement="affine", transform=csv)
    result = check_placement("A", xenium_info, info, settings)
    assert result.ok
    assert result.implied_pixel_size_um == pytest.approx(ps)
    assert result.overlap_fraction > 0.99


def test_affine_transform_in_wrong_format_is_flagged(xenium_info, tmp_path):
    h, w = xenium_info.image_shape
    ps = 2 * xenium_info.pixel_size_um
    path = tmp_path / "half.ome.tif"
    write_ome_tiff(path, np.zeros((1, h // 2, w // 2), np.uint16), ["DAPI"], ps)
    csv = tmp_path / "m.csv"
    csv.write_text("2,0,0\n0,2,0\n0,0,1\n")  # pixel to pixel, but declared as µm
    info = inspect_protein_image(path, ChannelsConfig())
    result = check_placement(
        "A", xenium_info, info, ProteinConfig(image=path, placement="affine", transform=csv)
    )
    assert any(f.level == "warn" and "transform format" in f.message for f in result.findings)
    # Declared correctly, the same file is fine.
    fixed = ProteinConfig(
        image=path, placement="affine", transform=csv, transform_format="xenium_explorer"
    )
    assert check_placement("A", xenium_info, info, fixed).implied_pixel_size_um == pytest.approx(ps)


def test_affine_without_overlap_fails(xenium_info, tmp_path):
    path = tmp_path / "far.ome.tif"
    write_ome_tiff(path, np.zeros((1, 64, 64), np.uint16), ["DAPI"], 0.5)
    csv = tmp_path / "m.csv"
    csv.write_text("0.5,0,100000\n0,0.5,0\n0,0,1\n")
    info = inspect_protein_image(path, ChannelsConfig())
    result = check_placement(
        "A", xenium_info, info, ProteinConfig(image=path, placement="affine", transform=csv)
    )
    assert not result.ok
