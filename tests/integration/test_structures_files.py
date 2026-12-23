"""Files the structures step may and may not delete or replace in its output folder.

The step runs on a small synthetic section with two painted plaques. Files it wrote itself
are replaced on a rerun; files of the user (edited, added or configured as input) stay.
"""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from tests.conftest import write_config
from tests.integration.test_structures_step import DISKS_UM, SMALL, STRIP_X_UM
from typer.testing import CliRunner

from anzu import synthetic
from anzu.cli import app
from anzu.structure_files import RECORD_NAME, current_file
from anzu.structure_segmentation import read_geojson, read_labels
from anzu.structures import read_masks

runner = CliRunner()


@pytest.fixture(scope="module")
def stain(tmp_path_factory, large_section):
    """A structure entry: a stain with two plaques, on the Xenium grid."""
    path = tmp_path_factory.mktemp("files") / "abeta.ome.tif"
    image = synthetic.write_structure_image(large_section, path, unstained_from_x_um=STRIP_X_UM,
                                            disks_um=DISKS_UM)  # fmt: skip
    return {"name": "plaques", "image": str(image.path), "channel": "Abeta"}


def _run(tmp_path, section, *structures, command="structures", sample="A", exit_code=0,
         more_samples=()):  # fmt: skip
    """Run a step with these structure entries on each sample; return the output folder."""
    entries = [{"id": s, "transcriptomics": {"path": str(section.path)},
                "structures": list(structures)} for s in (sample, *more_samples)]  # fmt: skip
    config = write_config(tmp_path / "anzu.yaml", entries, **SMALL)
    result = runner.invoke(app, [command, str(config)])
    assert result.exit_code == exit_code, f"{result.output}\n{result.exception!r}"
    return tmp_path / "out"


def _censor_first_kept(path):
    """Edit a curation template as a user would: one kept plaque censors instead."""
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    table.loc[table.index[table["role"] == "kept"][0], "action"] = "censor"
    table.to_csv(path, index=False)
    return path.read_bytes()


def test_a_configured_curation_file_edited_in_place_survives(tmp_path, large_section, stain):
    out = _run(tmp_path, large_section, stain)
    template = out / "structures" / "curation" / "A_plaques.csv"
    edited = _censor_first_kept(template)
    configured = {**stain, "curation": str(template)}
    for _ in range(2):  # the second rerun replaces the step's own new template
        _run(tmp_path, large_section, configured)
        assert template.read_bytes() == edited
        names = sorted(p.name for p in template.parent.iterdir())
        assert names == ["A_plaques.csv", "A_plaques_new.csv"]
        region = pd.read_csv(out / "tables" / "structure_regions.csv").iloc[0]
        assert region["n_kept"] == 1 and region["n_curated"] == 1


def test_a_user_geojson_in_the_structures_folder_survives(tmp_path, large_section, stain):
    out = _run(tmp_path, large_section, stain)
    drawn = out / "structures" / "my_outlines.geojson"
    drawn.write_text('{"type": "FeatureCollection", "features": []}')
    _run(tmp_path, large_section, stain)
    assert drawn.is_file(), "the structures step deleted a file it did not write"
    assert drawn.read_text() == '{"type": "FeatureCollection", "features": []}'
    assert ("info", "structures/my_outlines.geojson") in _kept(out)


def _kept(out):
    """Level and path of every file that the step's findings say was kept."""
    findings = json.loads((out / "results" / "structures.json").read_text())["findings"]
    return [(f["level"], word.strip(".,")) for f in findings if "ept" in f["message"]
            for word in f["message"].split() if "/" in word]  # fmt: skip


def _files(out):
    """Every file in structures/ and every figure of the step, relative to the output folder."""
    return sorted(p.relative_to(out).as_posix()
                  for p in [*(out / "structures").rglob("*"), *(out / "figures").iterdir()]
                  if p.is_file())  # fmt: skip


def _squares(path):
    """Write one ready-made outline (a square, in µm)."""
    ring = [[100, 100], [120, 100], [120, 120], [100, 120], [100, 100]]
    path.write_text(json.dumps({"type": "Polygon", "coordinates": [ring]}))
    return {"name": "vessels", "polygons": str(path)}


def test_files_of_removed_names_and_samples_are_deleted(tmp_path, large_section, stain):
    vessels = _squares(tmp_path / "vessels.geojson")
    out = _run(tmp_path, large_section, stain, vessels)
    before = _files(out)
    assert any("vessels" in f for f in before) and any("gallery_A.png" in f for f in before)
    _run(tmp_path, large_section, vessels, sample="B")
    after = _files(out)
    assert not [f for f in after if "plaques" in f or "/A_" in f or "gallery_A" in f]
    assert "structures/masks/B_vessels.ome.tif" in after
    assert "figures/structures_vessels_gallery_B.svg" in after
    assert _kept(out) == []


def test_an_edited_template_that_is_not_configured(tmp_path, large_section, stain):
    out = _run(tmp_path, large_section, stain)
    template = out / "structures" / "curation" / "A_plaques.csv"
    original = template.read_bytes()
    before = _files(out)
    edited = _censor_first_kept(template)
    for _ in range(2):
        _run(tmp_path, large_section, stain)
        assert template.read_bytes() == edited
        assert template.with_name("A_plaques_new.csv").read_bytes() == original
        assert set(_files(out)) - set(before) == {"structures/curation/A_plaques_new.csv"}
    assert "A_plaques_new.csv" in (out / "report.html").read_text()


def test_configured_outlines_and_region_in_the_output_folder(tmp_path, large_section, stain):
    """The step's own, unchanged file for editing is kept once it is an input."""
    out = _run(tmp_path, large_section, stain)
    editing = out / "structures" / "editing" / "A_plaques.geojson"
    content = editing.read_bytes()
    entry = {"name": "plaques", "polygons": str(editing), "stained_region": str(editing),
             "polygon_units": "reference_px"}  # fmt: skip
    for _ in range(2):
        _run(tmp_path, large_section, entry)
        assert editing.read_bytes() == content
        assert pd.read_csv(out / "tables" / "structure_regions.csv").iloc[0]["n_kept"] == 2
    assert len(list(editing.parent.iterdir())) == 2


@pytest.mark.parametrize("record", [True, False])
def test_a_configured_mask_in_the_output_folder(tmp_path, large_section, stain, record):
    """Also in a folder without a record.

    With a record, a last run no longer configures the mask: it stays the user's own, and
    anzu's version is still written next to it. (That the mask stays when it was configured
    after a failed first run is tested in the unit tests of the record.)
    """
    out = _run(tmp_path, large_section, stain)
    mask = out / "structures" / "masks" / "A_plaques.ome.tif"
    pixels = np.zeros(large_section.image_shape, np.uint8)
    pixels[400:500, 300:400] = 1
    tifffile.imwrite(mask, pixels)
    content = mask.read_bytes()
    if not record:
        (out / RECORD_NAME).unlink()
    _run(tmp_path, large_section, {"name": "plaques", "mask": str(mask)})
    assert mask.read_bytes() == content
    masks, _ = read_masks(mask.with_name("A_plaques_new.ome.tif"))
    assert masks["tissue"].any()
    labels, _ = read_labels(current_file(out, "structures/masks/A_plaques_labels.ome.tif"))
    assert labels.max() == 1
    if record:
        _run(tmp_path, large_section, stain)
        assert mask.read_bytes() == content, "the structures step replaced a mask of the user"
        current = current_file(out, "structures/masks/A_plaques.ome.tif")
        assert current.name == "A_plaques_new.ome.tif"
        assert read_masks(current)[0]["tissue"].any()


def test_an_output_folder_without_a_record(tmp_path, large_section, stain):
    """Every file is kept and listed, and anzu writes _new versions: masks are no exception."""
    out = _run(tmp_path, large_section, stain)
    written = [f for f in _files(out) if f.startswith("structures/") and f != RECORD_NAME]
    (out / RECORD_NAME).unlink()
    others = ["structures/masks/A_vessels.ome.tif", "figures/structures_vessels_regions.png"]
    for name in (*written, *others):
        (out / name).write_bytes(b"unrecorded")
    for level in ("warn", "info"):  # the second run replaces the _new files of the first
        _run(tmp_path, large_section, stain)
        assert all((out / name).read_bytes() == b"unrecorded" for name in (*written, *others))
        kept = _kept(out)
        assert all((level, name) in kept for name in (*written, *others))
        assert {f for f in _files(out) if "_new" in f} == {
            "structures/curation/A_plaques_new.csv", "structures/plaques_new.geojson",
            "structures/editing/A_plaques_new.geojson", "structures/masks/A_plaques_new.ome.tif",
            "structures/masks/A_plaques_labels_new.ome.tif",
        }  # fmt: skip
        current = current_file(out, "structures/masks/A_plaques.ome.tif")
        assert current.name == "A_plaques_new.ome.tif"
        assert read_masks(current)[0]["tissue"].any()


def test_the_report_shows_a_figure_under_its_new_name(tmp_path, large_section, stain):
    """A configured input with the name of a figure is kept, and the figure is renamed."""
    out = tmp_path / "out"
    usual = out / "figures" / "structures_plaques_regions.png"
    usual.parent.mkdir(parents=True)
    pixels = np.zeros(large_section.image_shape, np.uint8)
    pixels[400:500, 300:400] = 1
    tifffile.imwrite(usual, pixels)
    content = usual.read_bytes()
    # Given as region.tif, a link to it: an image is recognized by its ending.
    (tmp_path / "region.tif").symlink_to(usual)
    _run(tmp_path, large_section, {**stain, "stained_region": str(tmp_path / "region.tif")})
    assert usual.read_bytes() == content
    results = json.loads((out / "results" / "structures.json").read_text())
    figures = [name for name, _ in results["figures"]]
    assert "structures_plaques_regions_new" in figures
    assert "structures_plaques_regions" not in figures
    for figure in figures:
        assert (out / "figures" / f"{figure}.svg").is_file()


def test_a_corrupt_record_replaces_nothing(tmp_path, large_section, stain):
    out = _run(tmp_path, large_section, stain)
    (out / RECORD_NAME).write_text("{")
    mask = out / "structures" / "masks" / "A_plaques.ome.tif"
    mask.write_bytes(b"edited")
    _run(tmp_path, large_section, stain)
    assert mask.read_bytes() == b"edited"
    assert ("warn", "structures/masks/A_plaques.ome.tif") in _kept(out)
    assert read_masks(current_file(out, "structures/masks/A_plaques.ome.tif"))[0]["tissue"].any()


def test_a_run_that_stopped_halfway(tmp_path, large_section, stain, monkeypatch):
    out = _run(tmp_path, large_section, stain)
    complete = _files(out)
    drawn = out / "structures" / "editing" / "mine.geojson"
    drawn.write_text("mine")

    def stop(*args, **kwargs):
        raise RuntimeError("stopped")

    # Stops after the masks, the labels and the template were written.
    monkeypatch.setattr("anzu.steps.write_for_editing", stop)
    with pytest.raises(AssertionError, match="stopped"):
        _run(tmp_path, large_section, stain)
    monkeypatch.undo()
    assert (out / "structures" / "curation" / "A_plaques.csv").is_file()
    _run(tmp_path, large_section, stain)
    assert _files(out) == sorted([*complete, "structures/editing/mine.geojson"])
    assert drawn.read_text() == "mine"


def test_later_steps_read_the_current_version(tmp_path, large_section, stain):
    """With edited masks and outlines kept, proximity and the export use anzu's own."""
    import spatialdata as sd

    out = _run(tmp_path, large_section, stain, command="run")
    summary = (out / "tables" / "proximity_summary.csv").read_text()
    outlines = out / "structures" / "plaques.geojson"
    ids = sorted(read_geojson(outlines))
    edited = [outlines, out / "structures" / "masks" / "A_plaques.ome.tif",
              out / "structures" / "masks" / "A_plaques_labels.ome.tif"]  # fmt: skip
    for path in edited:
        path.write_bytes(b"edited")
    # Until the structures step ran again, anzu's version does not exist: say so.
    config = str(tmp_path / "anzu.yaml")
    for command in (["proximity", config], ["export", config, "--to", "spatialdata"]):
        result = runner.invoke(app, command)
        assert result.exit_code == 1, result.output
        assert "changed after the structures step wrote it" in " ".join(result.output.split())
    # anzu run resolves it: the structures step runs again, although nothing else changed.
    _run(tmp_path, large_section, stain, command="run")
    steps = json.loads((out / "run.json").read_text())["last_run"]["steps"]
    actions = {step["step"]: step["action"] for step in steps}
    assert actions["structures"] == "ran" and actions["proximity"] == "ran"
    _run(tmp_path, large_section, stain)
    assert all(path.read_bytes() == b"edited" for path in edited)
    _run(tmp_path, large_section, stain, command="proximity")
    assert (out / "tables" / "proximity_summary.csv").read_text() == summary
    result = runner.invoke(app, ["export", config, "--to", "spatialdata"])
    assert result.exit_code == 0, result.output
    shapes = sd.read_zarr(out / "anzu_spatialdata.zarr").shapes
    assert sorted(shapes["A_plaques"].index) == ids and len(ids) == 2
