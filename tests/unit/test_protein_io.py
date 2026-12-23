import numpy as np
import pytest
import tifffile

from anzu.config import ChannelsConfig
from anzu.io.protein import clean_channel_names, inspect_protein_image, open_level
from anzu.synthetic import write_ome_tiff


def test_reads_synthetic_metadata(protein_image, xenium_section):
    info = inspect_protein_image(protein_image.path, ChannelsConfig())
    assert info.channel_names == protein_image.channel_names
    assert info.shape == (len(protein_image.channel_names), *xenium_section.image_shape)
    assert info.pixel_size_um == pytest.approx(xenium_section.pixel_size_um)
    assert info.pixel_size_source == "metadata"
    assert info.dtype == "uint16" and info.bit_depth == 16
    assert info.is_ome and info.is_tiled and info.tile_shape == (256, 256)
    assert len(info.level_shapes) > 1
    assert info.warnings == []


def test_open_level_is_lazy_and_correct(protein_image):
    lazy = open_level(protein_image.path, 0)
    assert lazy.shape[0] == len(protein_image.channel_names)
    np.testing.assert_array_equal(
        lazy[:, 10:20, 30:40].compute(), tifffile.imread(protein_image.path)[:, 10:20, 30:40]
    )
    assert open_level(protein_image.path, 1).shape[1] == lazy.shape[1] // 2


def test_cleaning_renaming_and_exclusion(tmp_path):
    path = tmp_path / "x.ome.tif"
    raw = ["DAPI - Hoechst (UV)", "Pan-Cytokeratin - Opal 690", "CD3 - Opal 520 (Cy3)"]
    write_ome_tiff(path, np.zeros((3, 64, 64), np.uint16), raw, 0.5)
    settings = ChannelsConfig(rename={"Pan-Cytokeratin": "PanCK"}, exclude=["CD3", "CD99"])
    info = inspect_protein_image(path, settings)
    assert info.raw_channel_names == raw
    assert info.channel_names == ["DAPI", "PanCK", "CD3"]
    assert info.excluded == ["CD3"]
    assert any("CD99" in w for w in info.warnings)  # a typo in exclude is reported


def test_unused_rename_is_reported(tmp_path):
    path = tmp_path / "x.ome.tif"
    write_ome_tiff(path, np.zeros((2, 64, 64), np.uint16), ["DAPI", "CD45"], 0.5)
    info = inspect_protein_image(path, ChannelsConfig(rename={"CD54": "ICAM1"}))
    assert any("CD54" in w for w in info.warnings)


def test_duplicate_names_after_cleaning_are_an_error():
    with pytest.raises(ValueError, match="not unique"):
        clean_channel_names(["CD3 - Opal 520", "CD3 - Opal 570"], ChannelsConfig())


def test_8bit_and_untiled_images_are_flagged(tmp_path):
    path = tmp_path / "flat.ome.tif"
    tifffile.imwrite(
        path, np.zeros((2, 300, 300), np.uint8), ome=True,
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI", "CD45"]},
                  "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5},
    )  # fmt: skip
    info = inspect_protein_image(path, ChannelsConfig())
    assert not info.is_tiled
    assert any("8-bit" in w for w in info.warnings)
    assert any("not stored in tiles" in w for w in info.warnings)


def test_pixel_size_units_are_converted(tmp_path):
    path = tmp_path / "nm.ome.tif"
    tifffile.imwrite(
        path, np.zeros((1, 32, 32), np.uint16), ome=True,
        metadata={"axes": "CYX", "Channel": {"Name": ["DAPI"]}, "PhysicalSizeX": 507,
                  "PhysicalSizeXUnit": "nm", "PhysicalSizeY": 507, "PhysicalSizeYUnit": "nm"},
    )  # fmt: skip
    assert inspect_protein_image(path, ChannelsConfig()).pixel_size_um == pytest.approx(0.507)


def test_plain_tiff_needs_channel_csv_and_pixel_size(tmp_path):
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((2, 32, 32), np.uint16))
    with pytest.raises(ValueError, match="channel CSV"):
        inspect_protein_image(path, ChannelsConfig())
    csv = tmp_path / "channels.csv"
    csv.write_text("index,name\n1,CD45\n0,DAPI\n")
    info = inspect_protein_image(
        path, ChannelsConfig(), channel_csv=csv, pixel_size_override_um=0.5
    )
    assert info.channel_names == ["DAPI", "CD45"]  # sorted by index
    assert info.pixel_size_um == 0.5 and info.pixel_size_source == "config"


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        inspect_protein_image("does_not_exist.ome.tif", ChannelsConfig())
