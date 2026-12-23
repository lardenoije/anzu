import numpy as np
import tifffile

from anzu.io.images import TiledImage
from anzu.synthetic import write_ome_tiff


def test_read_regions_and_levels(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 60000, (3, 300, 400), dtype=np.uint16)
    path = tmp_path / "x.ome.tif"
    write_ome_tiff(path, data, ["DAPI", "A", "B"], 0.5, tile_px=64, min_level_px=32)
    image = TiledImage(path, ["DAPI", "A", "B"])
    assert image.level_shape(0) == (300, 400)
    assert image.n_levels > 1 and image.downsample(1) == (2.0, 2.0)
    np.testing.assert_array_equal(image.read(10, 70, 100, 190, channel=2), data[2, 10:70, 100:190])
    # Parts outside the image are filled with zeros.
    edge = image.read(-5, 5, 395, 405, channel=1)
    np.testing.assert_array_equal(edge[5:, :5], data[1, :5, 395:])
    assert (edge[:5] == 0).all() and (edge[:, 5:] == 0).all()
    assert image.channel_index("B") == 2


def test_single_channel_without_channel_axis(tmp_path):
    path = tmp_path / "y.tif"
    tifffile.imwrite(path, np.arange(100, dtype=np.uint16).reshape(10, 10))
    image = TiledImage(path)
    np.testing.assert_array_equal(image.read(2, 4, 3, 6), np.arange(100).reshape(10, 10)[2:4, 3:6])


def test_overview_level(tmp_path):
    path = tmp_path / "z.ome.tif"
    write_ome_tiff(
        path, np.zeros((1, 512, 512), np.uint16), ["DAPI"], 1.0, tile_px=64, min_level_px=32
    )
    image = TiledImage(path)
    assert image.level_shape(image.overview_level(200)) == (128, 128)
