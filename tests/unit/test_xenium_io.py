import numpy as np
import pytest

from anzu.io.xenium import inspect_xenium, platform_centroids, read_xenium_cells


def test_inspect_reads_metadata_only(xenium_section):
    info = inspect_xenium(xenium_section.path)
    assert info.pixel_size_um == pytest.approx(xenium_section.pixel_size_um)
    assert info.image_shape == xenium_section.image_shape
    assert info.n_cells == xenium_section.layout.n_cells
    assert info.software_version.startswith("xenium-")
    assert not info.resegmented
    assert info.morphology_image.name == "morphology_focus_0000.ome.tif"


def test_inspect_reports_missing_files(tmp_path):
    (tmp_path / "experiment.xenium").write_text("{}")
    with pytest.raises(FileNotFoundError, match="cell table"):
        inspect_xenium(tmp_path)


def test_read_cells(xenium_section):
    data = read_xenium_cells(xenium_section.path)
    ids = list(xenium_section.layout.cell_ids)
    assert list(data.table.obs["cell_id"]) == ids
    assert list(data.cell_boundaries.index) == ids
    np.testing.assert_allclose(platform_centroids(data.table), xenium_section.centroids_um)
    n_nuclei = sum(p is not None for p in xenium_section.layout.nucleus_polygons_um)
    assert len(data.nucleus_boundaries) == n_nuclei


def test_read_boundaries_matches_the_synthetic_polygons(xenium_section):
    from anzu.io.xenium import read_boundaries

    cells = read_boundaries(xenium_section.path, "cell")
    assert list(cells.index) == list(xenium_section.layout.cell_ids)
    assert not cells["degenerate"].any()
    for geom, poly in zip(cells.geometry, xenium_section.layout.cell_polygons_um, strict=True):
        np.testing.assert_allclose(np.asarray(geom.exterior.coords), poly, atol=1e-4)
