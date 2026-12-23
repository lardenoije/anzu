"""Registration check on synthetic images with known shifts, rotation and scale."""

import numpy as np
import pytest
from skimage.transform import AffineTransform, warp

from anzu.config import RegistrationQcConfig
from anzu.io.images import TiledImage
from anzu.qc.registration import check_registration, fit_affine, measure_tile, tissue_mask
from anzu.synthetic import fourier_shift, write_ome_tiff

SETTINGS = RegistrationQcConfig(tile_um=40, max_tiles=40, n_workers=2, warn_p90_um=0.5)


def run(section, dapi_like, tmp_path, matrix=None, pixel_um=None, settings=SETTINGS):
    """Write a one-channel protein DAPI image and run the check against the section."""
    ps = section.pixel_size_um
    path = tmp_path / "protein.ome.tif"
    write_ome_tiff(
        path, np.clip(dapi_like, 0, 65535).astype(np.uint16)[None], ["DAPI"], pixel_um or ps
    )
    reference = TiledImage(section.path / "morphology_focus" / "morphology_focus_0000.ome.tif")
    protein = TiledImage(path, ["DAPI"])
    matrix = np.diag([ps, ps, 1.0]) if matrix is None else matrix
    return check_registration("A", reference, ps, protein, 0, matrix, settings)


def test_sub_pixel_shift_is_recovered(large_section, tmp_path):
    dy, dx = 0.3, -0.7  # pixels; positive moves content down and right
    shifted = fourier_shift(large_section.dapi.astype(float), (dy, dx))
    result = run(large_section, shifted, tmp_path)
    ok = result.tiles[result.tiles["reliable"]]
    assert len(ok) >= 20
    ps = large_section.pixel_size_um
    np.testing.assert_allclose(ok["dy_um"], dy * ps, atol=0.05 * ps)
    np.testing.assert_allclose(ok["dx_um"], dx * ps, atol=0.05 * ps)
    assert result.summary["median_shift_um"] == pytest.approx(np.hypot(dx, dy) * ps, abs=0.03 * ps)
    assert any(f.level == "pass" and "median offset" in f.message for f in result.findings)


def test_no_shift_gives_near_zero(large_section, tmp_path):
    result = run(large_section, large_section.dapi.astype(float), tmp_path)
    assert result.summary["median_shift_um"] < 0.02 * large_section.pixel_size_um
    assert result.summary["fraction_reliable"] > 0.9


def test_rotation_and_scale_are_recovered_by_the_affine_fit(large_section, tmp_path):
    h, w = large_section.dapi.shape
    angle, scale = np.radians(0.3), 1.003
    center = np.array([w / 2, h / 2])
    # Content at q appears at T(q): rotate and scale about the image center.
    forward = (AffineTransform(translation=-center) + AffineTransform(rotation=angle, scale=scale)
               + AffineTransform(translation=center))  # fmt: skip
    moved = warp(large_section.dapi.astype(float), forward.inverse, order=3, preserve_range=True)
    result = run(
        large_section, moved, tmp_path, settings=SETTINGS.model_copy(update={"max_tiles": 80})
    )
    affine = result.summary["affine"]
    assert affine is not None
    assert affine["rotation_deg"] == pytest.approx(0.3, abs=0.01)
    assert affine["scale"] == pytest.approx(scale, abs=3e-4)
    # Around the center the offsets cancel; at the edges rotation and scale add up.
    assert affine["max_rotation_scale_displacement_um"] > 0.5
    assert any(f.level == "warn" and "affine fit" in f.message for f in result.findings)


def test_unrelated_content_is_unreliable(large_section, tmp_path):
    rng = np.random.default_rng(0)
    moved = large_section.dapi.astype(float).copy()
    half = moved.shape[1] // 2
    moved[:, :half] = rng.normal(1000, 300, moved[:, :half].shape)  # noise, no nuclei
    result = run(large_section, moved, tmp_path)
    tiles = result.tiles
    left = tiles["center_x_um"] < half * large_section.pixel_size_um - SETTINGS.tile_um / 2
    right = tiles["center_x_um"] > half * large_section.pixel_size_um + SETTINGS.tile_um / 2
    assert not tiles.loc[left, "reliable"].any()
    assert tiles.loc[right, "reliable"].mean() > 0.8


def test_affine_placement_gives_the_same_offset_in_um(large_section, tmp_path):
    # A protein image at half resolution (2 × 2 block means of a shifted DAPI), placed with
    # a matrix. The offset in µm must match the shift applied at full resolution.
    dy, dx = 1.0, 0.6
    shifted = fourier_shift(large_section.dapi.astype(float), (dy, dx))
    h, w = (s // 2 * 2 for s in shifted.shape)
    half = shifted[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    ps = large_section.pixel_size_um
    matrix = np.diag([2 * ps, 2 * ps, 1.0])
    result = run(large_section, half, tmp_path, matrix=matrix, pixel_um=2 * ps)
    ok = result.tiles[result.tiles["reliable"]]
    assert len(ok) >= 20
    assert ok["dy_um"].median() == pytest.approx(dy * ps, abs=0.15 * ps)
    assert ok["dx_um"].median() == pytest.approx(dx * ps, abs=0.15 * ps)


def test_measure_tile_sign_convention():
    rng = np.random.default_rng(1)
    from skimage.filters import gaussian

    reference = gaussian(rng.normal(size=(128, 128)), 2)
    moving = np.roll(reference, (3, -5), axis=(0, 1))  # content moved 3 down, 5 left
    out = measure_tile(reference, moving, 1.0, RegistrationQcConfig(smooth_um=0))
    assert out["reliable"]
    assert out["dy_um"] == pytest.approx(3, abs=0.05)
    assert out["dx_um"] == pytest.approx(-5, abs=0.05)


def test_empty_protein_tile_is_unreliable():
    reference = np.random.default_rng(2).normal(size=(64, 64))
    out = measure_tile(reference, np.zeros((64, 64)), 1.0, RegistrationQcConfig())
    assert not out["reliable"] and out["note"]


def test_partly_empty_tile_counts_only_zeros_where_xenium_has_signal():
    from skimage.filters import gaussian

    rng = np.random.default_rng(4)
    reference = gaussian(rng.uniform(size=(128, 128)), 2) + 1.0  # positive everywhere
    settings = RegistrationQcConfig(smooth_um=0)
    # A protein image cropped short of the Xenium image: zero where Xenium has signal.
    cropped = reference.copy()
    cropped[:, :40] = 0
    out = measure_tile(reference, cropped, 1.0, settings)
    assert not out["reliable"] and "partly empty" in out["note"]
    # Zero in both images (an area that was not scanned, as in trimmed test data): the rest
    # of the tile is still measured.
    padded_reference = reference.copy()
    padded_reference[:, :40] = 0
    out = measure_tile(padded_reference, cropped, 1.0, settings)
    assert out["reliable"]
    assert out["shift_um"] == pytest.approx(0, abs=0.05)


def test_fit_affine_on_exact_data():
    rng = np.random.default_rng(3)
    centers = rng.uniform(0, 5000, (50, 2))
    theta, s, t = np.radians(0.05), 1.0005, np.array([1.2, -0.4])
    linear = s * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    middle = centers.mean(axis=0)
    moved = (centers - middle) @ linear.T + middle + t
    fit = fit_affine(centers, moved - centers, centers)
    assert fit["rotation_deg"] == pytest.approx(0.05, abs=1e-6)
    assert fit["scale"] == pytest.approx(s, abs=1e-8)
    assert fit["translation_dx_um"] == pytest.approx(1.2, abs=1e-6)
    assert fit["residual_median_um"] < 1e-6


def test_fit_affine_needs_six_tiles():
    assert fit_affine(np.zeros((5, 2)), np.zeros((5, 2)), np.zeros((5, 2))) is None


def test_tissue_mask_finds_the_cells(large_section):
    # Surround the section with 100 µm of empty slide (background level with noise).
    ps = large_section.pixel_size_um
    pad = int(100 / ps)
    rng = np.random.default_rng(0)
    image = np.pad(large_section.dapi.astype(float), pad, constant_values=150)
    image += rng.normal(0, 10, image.shape) * (image == 150)
    mask = tissue_mask(image, ps)
    cells = np.pad(large_section.cell_labels > 0, pad)
    assert mask[cells].mean() > 0.95  # nearly all cell pixels are tissue
    border = np.zeros(image.shape, bool)
    border[: pad // 2] = border[-pad // 2 :] = True
    border[:, : pad // 2] = border[:, -pad // 2 :] = True
    assert mask[border].mean() < 0.01  # the empty slide is not
