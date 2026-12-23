"""Steps run by themselves while an input is missing, for example a drive that is not connected.

A step leaves out samples whose inputs it cannot read. It must not do so when that deletes the
earlier results of such a sample: those cannot be made again until the input is back.
"""

import json
import shutil

import pandas as pd
import pytest
import yaml
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app
from anzu.steps import STEP_TABLES

runner = CliRunner()


@pytest.fixture(scope="module")
def finished(tmp_path_factory, xenium_section, protein_image):
    """A finished run of two samples from their own copies of the inputs, each with a structure."""
    folder = tmp_path_factory.mktemp("missing")
    ring = [[30, 40], [40, 40], [40, 50], [30, 50], [30, 40]]
    entries = []
    for sample in ("A", "B"):
        shutil.copytree(xenium_section.path, folder / f"xenium_{sample}")
        shutil.copy(protein_image.path, folder / f"protein_{sample}.ome.tif")
        (folder / f"vessels_{sample}.geojson").write_text(json.dumps({
            "type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))  # fmt: skip
        entry = sample_entry(sample, xenium_section, protein_image)
        entry["transcriptomics"]["path"] = f"xenium_{sample}"
        entry["protein"]["image"] = f"protein_{sample}.ome.tif"
        entry["structures"] = [{"name": "vessels", "polygons": f"vessels_{sample}.geojson"}]
        entries.append(entry)
    config = write_config(
        folder / "anzu.yaml", entries,
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5},
            "registration": {"tile_um": 50}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4},
        marker_pairs=[{"gene": "PTPRC", "protein": "CD45"}],
        structures={"tissue": {"min_area_um2": 2000, "keep_holes_below_um2": 500}},
        proximity={"min_expected": 2},
        export={"formats": ["spatialdata"], "images": "lowres"},
    )  # fmt: skip
    data = yaml.safe_load(config.read_text())
    data["output_dir"] = "out"  # relative, so a copy of the folder is a study of its own
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    return folder


@pytest.fixture
def study(finished, tmp_path):
    """A copy of the finished run, to change."""
    return shutil.copytree(finished, tmp_path / "study")


def _contents(folder):
    """Every output that a step makes, by relative path. The report and the inspection of the
    inputs are left out: they show the state of the inputs now."""
    skip = {"report.html", "results/inputs.json"}
    files = {str(p.relative_to(folder)): p for p in folder.rglob("*") if p.is_file()}
    return {name: p.read_bytes() for name, p in files.items() if name not in skip}


@pytest.mark.parametrize("missing", [("B",), ("A", "B")])
def test_every_step_keeps_the_results_of_a_missing_sample(study, missing):
    """With one or with every Xenium folder gone, no step changes any of its results.

    That includes run.json, so with the folders back the results still count as up to date.
    """
    for sample in missing:
        (study / f"xenium_{sample}").rename(study / f"away_{sample}")
    before = _contents(study / "out")
    for step in STEP_TABLES:
        result = runner.invoke(app, [step, str(study / "anzu.yaml")])
        assert result.exit_code == 1, step
        assert "Nothing was changed" in result.output, step
        assert _contents(study / "out") == before, step


def test_the_structures_step_keeps_a_structure_whose_file_is_missing(study):
    """The sample itself is fine; only the outlines of its structure are gone."""
    (study / "vessels_B.geojson").unlink()
    before = _contents(study / "out")
    result = runner.invoke(app, ["structures", str(study / "anzu.yaml")])
    assert result.exit_code == 1 and "vessels: not run" in result.output
    assert _contents(study / "out") == before


def test_a_sample_removed_from_the_configuration_is_left_out(study):
    """What the message advises: without the sample in the configuration, the step runs."""
    shutil.rmtree(study / "xenium_B")
    config = study / "anzu.yaml"
    data = yaml.safe_load(config.read_text())
    data["samples"] = data["samples"][:1]
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["quantify", str(config)])
    assert result.exit_code == 0, result.output
    assert set(pd.read_parquet(study / "out/tables/protein_mean.parquet")["sample_id"]) == {"A"}


def test_a_sample_without_earlier_results_does_not_stop_the_others(study):
    """There is nothing to lose, so the other samples are measured, and it can be repeated."""
    shutil.rmtree(study / "xenium_B")
    shutil.rmtree(study / "out")
    for _ in range(2):
        result = runner.invoke(app, ["quantify", str(study / "anzu.yaml")])
        assert result.exit_code == 1 and "skipped: the inputs are not usable" in result.output
        table = pd.read_parquet(study / "out/tables/protein_mean.parquet")
        assert set(table["sample_id"]) == {"A"}


def test_the_spatialdata_export_keeps_a_store_with_images(study):
    """The images come from the original files; the earlier store is not replaced without them."""
    (study / "protein_B.ome.tif").unlink()
    store = study / "out" / "anzu_spatialdata.zarr"
    before = _contents(store)
    result = runner.invoke(app, ["export", str(study / "anzu.yaml"), "--to", "spatialdata"])
    assert result.exit_code == 1 and "the images of B are missing" in result.output
    assert _contents(store) == before
    # Without an earlier store there is nothing to lose: exported, and the gap is reported.
    shutil.rmtree(store)
    result = runner.invoke(app, ["export", str(study / "anzu.yaml"), "--to", "spatialdata"])
    assert result.exit_code == 0 and "export without images" in result.output
    images = {p.name for p in (store / "images").iterdir()}
    assert "A_protein" in images and "B_protein" not in images
