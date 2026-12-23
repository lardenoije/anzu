"""The check that cell outlines belong to the image they are used with."""

import json

import numpy as np
import pytest
import shapely

from anzu.cell_input import cell_findings, load_outlines, read_cells
from anzu.config import CellsConfig, ChannelsConfig, IdsQcConfig, ProteinConfig, SampleConfig
from anzu.io.cell_outlines import read_geojson_outlines
from anzu.io.images import TiledImage
from anzu.io.protein import inspect_protein_image
from anzu.qc.outline_fit import OutlineFit, measure_fit
from anzu.synthetic import make_layout, write_cell_outlines, write_protein_image


@pytest.fixture(scope="module")
def image(tmp_path_factory, large_section):
    """Protein image of the large section (about 300 µm)."""
    path = tmp_path_factory.mktemp("fit") / "protein.ome.tif"
    return write_protein_image(large_section, path, noise_sd=20, seed=3)


def sample(image, **cells):
    """Sample configuration with outlines on the image."""
    return SampleConfig(id="S", protein=ProteinConfig(image=image.path), cells=CellsConfig(**cells))


def findings(tmp_path, image, **cells):
    """Read the cells and judge them with the default thresholds."""
    info = inspect_protein_image(image.path, ChannelsConfig())
    s = sample(image, **cells)
    read = read_cells(s, info, tmp_path / "out")
    return read, [f for f in cell_findings(read, s, IdsQcConfig()) if f.level in ("fail", "warn")]


@pytest.mark.parametrize("nuclei", [True, False])
def test_fit_finds_the_offset(tmp_path, image, large_section, nuclei):
    px = large_section.pixel_size_um
    stain = TiledImage(image.path, only_channel=0)
    for offset in ((0.0, 0.0), (4.0, -2.0)):
        path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson", px, nuclei=nuclei,
                                   offset_um=offset)  # fmt: skip
        outlines = read_geojson_outlines(path, px)
        fit = measure_fit(stain, px, outlines.cells, outlines.nuclei)
        assert fit.used_nuclei == nuclei and fit.n_windows > 0
        # The outlines have to move back by the offset (compared at about 0.4 µm per pixel).
        np.testing.assert_allclose(fit.shift_um, np.negative(offset), atol=0.45)
        assert fit.best_correlation > 0.5
        assert (fit.correlation > 0.5) == (offset == (0.0, 0.0))


def test_outlines_that_fit_pass(tmp_path, image, large_section):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson")
    read, problems = findings(tmp_path, image, polygons=path)
    assert problems == [] and read.fit_other_units is None
    assert (read.n_cells, read.n_nuclei, read.n_outside, read.n_degenerate) == (576, 576, 0, 0)


def test_wrong_units_are_recognized(tmp_path, image, large_section):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson")  # pixels
    _, problems = findings(tmp_path, image, polygons=path, units="um")
    assert [f.level for f in problems] == ["fail"]
    assert "set cells.units to image_px" in problems[0].message
    um = write_cell_outlines(large_section.layout, tmp_path / "um.geojson", pixel_size_um=1.0)
    _, problems = findings(tmp_path, image, polygons=um)
    assert "set cells.units to um" in problems[0].message


def test_outlines_of_another_section_fail(tmp_path, image):
    # A different arrangement of cells: the synthetic grid spacing is changed, because two
    # grids with the same spacing would fit each other.
    other = make_layout(n_rows=17, n_cols=17, spacing_um=17.3, seed=9)
    path = write_cell_outlines(other, tmp_path / "c.geojson")
    _, problems = findings(tmp_path, image, polygons=path)
    assert problems and problems[0].level == "fail"
    assert "do not follow the nuclear stain" in problems[0].message
    assert "drawn on this image" in problems[0].message


@pytest.mark.parametrize(("offset", "level"), [(0.5, None), (2.2, "warn"), (3.6, "fail")])
def test_displaced_outlines(tmp_path, image, large_section, offset, level):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson", offset_um=(offset, 0))
    _, problems = findings(tmp_path, image, polygons=path)
    assert [f.level for f in problems] == ([] if level is None else [level])
    if level:
        assert "displaced" in problems[0].message or "do not follow" in problems[0].message


def test_outlines_outside_the_image_cannot_be_compared(tmp_path, image, large_section):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson", offset_um=(900, 0))
    read, problems = findings(tmp_path, image, polygons=path)
    assert read.n_outside == read.n_cells and problems[0].level == "fail"


def test_duplicated_ids_fail_and_the_check_can_be_turned_off(tmp_path, image, large_section):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson", offset_um=(6, 0))
    ids = large_section.layout.cell_ids
    path.write_text(path.read_text().replace(f'"{ids[1]}"', f'"{ids[0]}"'))
    s = sample(image, polygons=path)
    read = read_cells(s, inspect_protein_image(image.path, ChannelsConfig()), tmp_path / "out")
    off = cell_findings(read, s, IdsQcConfig(outline_fit_min_correlation=-1))
    assert [f.message.split(" (")[0] for f in off if f.level == "fail"] == [
        "cell IDs occur more than once"]  # fmt: skip
    assert any("not checked" in f.message for f in off)


def test_cells_without_an_id_are_kept_and_reported(tmp_path, image, large_section):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson")
    data = json.loads(path.read_text())
    cells = [f for f in data["features"] if f["properties"]["objectType"] == "cell"]
    del cells[1]["id"]
    path.write_text(json.dumps(data))
    s = sample(image, polygons=path)
    read = read_cells(s, inspect_protein_image(image.path, ChannelsConfig()), tmp_path / "out")
    ids = list(large_section.layout.cell_ids)
    ids[1] = "no_id_1"
    for kind in ("cell", "nucleus"):  # every cell of this section has a nucleus
        assert list(load_outlines(read, kind)["cell_id"]) == ids
    notes = [f.message for f in cell_findings(read, s, IdsQcConfig()) if f.level == "info"]
    assert read.ids_from_file and any("1 of 576 cells has no ID in the file" in n for n in notes)


def test_results_are_kept_until_the_file_changes(tmp_path, image, large_section, monkeypatch):
    path = write_cell_outlines(large_section.layout, tmp_path / "c.geojson")
    first, _ = findings(tmp_path, image, polygons=path)
    loaded = load_outlines(first, "cell")
    direct = read_geojson_outlines(path, large_section.pixel_size_um).cells
    assert list(loaded.index) == list(direct.index) and loaded.index.name == "cell_id"
    assert shapely.equals(loaded.geometry.to_numpy(), direct.geometry.to_numpy()).all()
    assert len(load_outlines(first, "nucleus")) == 576

    calls = []
    import anzu.cell_input as module

    original = module.read_outlines_for
    monkeypatch.setattr(module, "read_outlines_for", lambda *a: calls.append(1) or original(*a))
    again, _ = findings(tmp_path, image, polygons=path)
    assert again == first and calls == []
    write_cell_outlines(large_section.layout, path, nuclei=False)
    changed, _ = findings(tmp_path, image, polygons=path)
    assert calls == [1] and changed.n_nuclei is None


def test_fit_round_trip():
    fit = OutlineFit(0.5, 0.6, (1.0, -2.0), 3, True)
    assert OutlineFit.from_dict(fit.to_dict()) == fit
    assert fit.distance_um == pytest.approx(5**0.5)
    assert (
        OutlineFit.from_dict(OutlineFit(None, None, None, 0, False).to_dict()).distance_um is None
    )
