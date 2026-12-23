"""Fingerprints, step decisions of `anzu run`, and the outlines table."""

import json
import os
from pathlib import Path

import anndata as ad
import geopandas as gpd
import h5py
import mudata as md
import numpy as np
import pandas as pd
import pytest
import shapely
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app
from anzu.config import load_config
from anzu.outlines import OutlineWriter, outline_table, read_outlines
from anzu.outputs import file_identity, fingerprint, mark_not_run, record_step, write_json
from anzu.pipeline import OUTPUT, decide, run_pipeline, steps_for, unmet
from anzu.quantify import quantify_sample
from anzu.steps import run_structures
from anzu.structure_distances import DISTANCE_FIELDS
from anzu.structure_files import StructureFiles, output_names


@pytest.fixture
def config(tmp_path, xenium_section, protein_image):
    path = write_config(tmp_path / "anzu.yaml", [sample_entry("A", xenium_section, protein_image)])
    return load_config(path)


def _changed(config, **sections):
    """A copy of the configuration with some settings changed."""
    data = config.model_dump()
    for dotted, value in sections.items():
        *parents, last = dotted.split("__")
        target = data
        for p in parents:
            target = target[p]
        target[last] = value
    return type(config).model_validate(data)


def test_fingerprint_follows_the_settings_a_step_reads(config):
    other = _changed(config, integration__leiden_resolution__rna=0.9)
    assert fingerprint(other, "integrate") != fingerprint(config, "integrate")
    assert fingerprint(other, "quantify") == fingerprint(config, "quantify")
    assert fingerprint(other, "qc") == fingerprint(config, "qc")
    # A quantification setting also changes the steps that read its outputs.
    other = _changed(config, quantify__tile_um=123.0)
    for step in ("quantify", "qc", "agreement", "integrate"):
        assert fingerprint(other, step) != fingerprint(config, step), step
    assert fingerprint(other, "qc-registration") == fingerprint(config, "qc-registration")


def test_the_tissue_mask_settings_rerun_the_steps_that_use_the_mask(config):
    other = _changed(config, structures__tissue__close_um=40.0)
    for step in ("qc", "integrate", "structures"):  # qc measures the background integrate uses
        assert fingerprint(other, step) != fingerprint(config, step), step
    for step in ("quantify", "qc-registration"):
        assert fingerprint(other, step) == fingerprint(config, step), step


def test_file_identity_uses_size_and_time_not_content(tmp_path):
    path = tmp_path / "f.txt"
    assert file_identity(path) == [["missing"]]
    path.write_text("abc")
    first = file_identity(path)
    path.write_text("abcd")
    assert file_identity(path) != first
    folder = tmp_path / "xenium"
    (folder / "sub").mkdir(parents=True)
    (folder / "sub" / "a.bin").write_bytes(b"1")
    assert file_identity(folder) == [["sub/a.bin", 1, (folder / "sub/a.bin").stat().st_mtime_ns]]


def _record_all(config, worst=None):
    """Write a run.json in which every step ran with the current fingerprints."""
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)
    steps = {}
    for step in steps_for(config):
        if step == "integrate":
            _write_mudata(config, [])  # an empty file counts as damaged
        elif step in OUTPUT:
            (out / OUTPUT[step]).parent.mkdir(parents=True, exist_ok=True)
            (out / OUTPUT[step]).touch()
        if step != "report":
            steps[step] = {"fingerprint": fingerprint(config, step),
                           "worst_finding": (worst or {}).get(step, "pass")}  # fmt: skip
    (out / "run.json").write_text(json.dumps({"steps": steps}))
    # The structures step always records its files; without them the plan reruns it.
    files = StructureFiles(config)
    files.start()
    names = {output_names(entry.name, sample.id)[kind] for sample in config.samples
             for entry in sample.structures
             for kind in ("masks", "labels", "outlines")}  # fmt: skip
    for name in sorted(names):
        with files.writing(name) as path:
            path.touch()
    files.finish()


def _ran(decisions):
    return {d.step for d in decisions if d.run}


def _needed(config):
    """Steps that apply to the configuration (no sample has structures here)."""
    return {d.step for d in decide(config) if d.needed}


def test_unchanged_steps_are_skipped(config):
    assert "structures" not in _needed(config)
    assert _ran(decide(config)) == _needed(config)  # nothing ran yet
    _record_all(config)
    assert _ran(decide(config)) == {"inspect", "report"}
    assert _ran(decide(config, force=True)) == _needed(config)
    assert _ran(decide(config, from_step="agreement")) == {"inspect", "agreement", "integrate",
                                                          "report"}  # fmt: skip
    with pytest.raises(ValueError, match="not a step"):
        decide(config, from_step="export-seurat")  # not listed in export.formats


def test_a_rerun_step_reruns_the_steps_that_read_its_outputs(config):
    _record_all(config, worst={"qc": "fail"})
    decisions = {d.step: d for d in decide(config)}
    assert decisions["qc"].reason == "a check failed last time"
    assert decisions["agreement"].run and "qc" in decisions["agreement"].reason
    assert decisions["integrate"].run
    assert not decisions["quantify"].run and not decisions["qc-registration"].run


def test_a_step_reruns_when_one_it_reads_ran_after_it(config):
    # `anzu qc` before `anzu quantify`: qc had no protein values to filter on.
    _record_all(config)
    path = config.output_dir / "run.json"
    run = json.loads(path.read_text())
    for step, time in (("quantify", "02/01/2026 09:00:00"), ("qc", "31/12/2025 10:00:00")):
        run["steps"][step]["finished"] = time
    path.write_text(json.dumps(run))
    decisions = {d.step: d for d in decide(config)}
    assert decisions["qc"].run and "ran after it: quantify" in decisions["qc"].reason
    assert not decisions["quantify"].run
    assert decisions["integrate"].run


def test_missing_output_reruns_the_step(config):
    _record_all(config)
    (config.output_dir / "anzu.h5mu").unlink()
    assert _ran(decide(config)) == {"inspect", "integrate", "report"}


def test_an_empty_mudata_file_reruns_integrate(config):
    _record_all(config)
    (config.output_dir / "anzu.h5mu").write_bytes(b"")
    decisions = {d.step: d for d in decide(config)}
    assert decisions["integrate"].reason == "its output anzu.h5mu is damaged or incomplete"
    assert _ran(decisions.values()) == {"inspect", "integrate", "report"}


def test_a_step_stopped_while_it_is_marked_as_not_needed_reruns(config, monkeypatch):
    # Its results file already says "not run", but its record is still there.
    _record_all(config)
    path = config.output_dir / "results" / "agreement.json"

    def stop(file, data):
        write_json(file, data)
        if file == path:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("anzu.outputs.write_json", stop)
        with pytest.raises(KeyboardInterrupt):
            mark_not_run(config, "agreement", "no sample has a protein image")
    decisions = {d.step: d for d in decide(config)}
    assert decisions["agreement"].reason == INTERRUPTED
    assert _ran(decisions.values()) == {"inspect", "agreement", "report"}


def test_an_error_while_writing_json_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    write_json(path, {"steps": {"qc": {}}})
    before = path.read_text()
    write_text = Path.write_text

    def full_disk(self, text, **kwargs):
        write_text(self, text[: len(text) // 2], **kwargs)
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", full_disk)
        with pytest.raises(OSError, match="No space left"):
            write_json(path, {"steps": {"qc": {}, "integrate": {}}})
    assert path.read_text() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("command", ["run", "report"])
def test_an_unreadable_run_record_is_named(config, tmp_path, command):
    _record_readable(config)
    path = config.output_dir / "run.json"
    path.write_text(path.read_text()[:100])
    result = CliRunner().invoke(app, [command, str(tmp_path / "anzu.yaml")])
    message = result.output if command == "run" else str(result.exception)
    assert result.exit_code == (2 if command == "run" else 1)
    assert f"{path} cannot be read" in message
    assert "Delete it" in message and "every step runs again" in message
    assert path.stat().st_size == 100  # not repaired or treated as missing
    path.unlink()
    assert _ran(decide(config)) == _needed(config)


class _ReachedError(Exception):
    """Raised by a stand-in for the first work of a step, so that a test can see it began."""


def _outputs(output_dir):
    """Every file in the output folder with its content, to compare before and after."""
    return {p: p.read_bytes() for p in sorted(Path(output_dir).rglob("*")) if p.is_file()}


@pytest.mark.parametrize("command", [
    ["qc-registration"], ["quantify"], ["qc"], ["structures"], ["agreement"], ["integrate"],
    ["proximity"], ["export", "--to", "seurat"], ["export", "--to", "spatialdata"],
])  # fmt: skip
def test_a_step_on_its_own_stops_at_an_unreadable_run_record_before_its_work(
    config, tmp_path, monkeypatch, command
):
    # Each step reads run.json when it marks itself, right before it writes its results. A
    # step run on its own would otherwise do all its work first and then stop without results.
    _record_readable(config)
    path = config.output_dir / "run.json"
    path.write_text(path.read_text()[:100])
    before = _outputs(config.output_dir)

    def reached(*args, **kwargs):
        raise _ReachedError

    # The first work of the analysis steps (inspecting the inputs), and of the exports
    # (reading anzu.h5mu).
    monkeypatch.setattr("anzu.steps.inspect_inputs", reached)
    monkeypatch.setattr("anzu.export._load", reached)
    result = CliRunner().invoke(app, [*command, str(tmp_path / "anzu.yaml")])
    assert isinstance(result.exception, ValueError), repr(result.exception)
    message = str(result.exception)
    assert f"{path} cannot be read" in message and "Delete it" in message
    assert _outputs(config.output_dir) == before


def test_quantify_on_its_own_measures_nothing_with_an_unreadable_run_record(
    config, tmp_path, monkeypatch
):
    yaml_path = str(tmp_path / "anzu.yaml")
    assert CliRunner().invoke(app, ["quantify", yaml_path]).exit_code == 0
    path = config.output_dir / "run.json"
    path.write_text(path.read_text()[:100])
    before = _outputs(config.output_dir)
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return quantify_sample(*args, **kwargs)

    monkeypatch.setattr("anzu.steps.quantify_sample", counted)
    result = CliRunner().invoke(app, ["quantify", yaml_path])
    assert isinstance(result.exception, ValueError), repr(result.exception)
    assert f"{path} cannot be read" in str(result.exception)
    assert calls == []  # stopped before it measured anything
    assert _outputs(config.output_dir) == before  # the earlier results are kept


def test_the_run_shows_that_the_mudata_file_is_damaged(removed, monkeypatch):
    _, without = removed
    (without.output_dir / "anzu.h5mu").write_bytes(b"")
    lines = []
    monkeypatch.setattr("anzu.pipeline.subprocess.call", lambda args: 0)
    run_pipeline(without, "anzu.yaml", echo=lines.append)
    (warning,) = [line for line in lines if "WARN" in line]
    assert warning.startswith("  WARN  structures: anzu.h5mu is damaged or incomplete")
    assert lines[lines.index(warning) - 1] == "\n=== structures ==="
    assert not any("not run: " in line for line in lines)  # the plan already says so


def test_exports_join_the_run_when_listed(config):
    other = _changed(config, export__formats=["spatialdata"])
    assert steps_for(other)[-2:] == ["export-spatialdata", "report"]
    _record_all(other)
    changed = _changed(other, export__images="lowres")
    assert _ran(decide(changed)) == {"inspect", "export-spatialdata", "report"}


def test_outline_table_round_trip(tmp_path):
    square = shapely.box(0, 0, 10, 10)
    cells = gpd.GeoDataFrame({"cell_id": ["a-1", "b-1"], "degenerate": [False, True]},
                             geometry=[square, shapely.Polygon()])  # fmt: skip
    nuclei = gpd.GeoDataFrame({"cell_id": ["a-1"], "degenerate": [False]},
                              geometry=[shapely.box(2, 2, 5, 5)])  # fmt: skip
    path = tmp_path / "boundaries.parquet"
    with OutlineWriter(path) as writer:
        writer.add(outline_table("S1", cells, nuclei))
        writer.add(outline_table("S2", cells, None))
    assert not path.with_suffix(".parquet.partial").exists()
    table = read_outlines(path)
    assert list(table["cell_key"]) == ["S1:a-1", "S1:b-1", "S1:a-1", "S2:a-1", "S2:b-1"]
    assert list(table["kind"]) == ["cell", "cell", "nucleus", "cell", "cell"]
    assert table.geometry.iloc[0].equals(square) and table.geometry.iloc[1].is_empty
    nucleus = read_outlines(path, sample_id="S1", kind="nucleus")
    assert len(nucleus) == 1 and nucleus.geometry.iloc[0].area == 9


def test_outline_writer_leaves_nothing_on_error(tmp_path):
    path = tmp_path / "boundaries.parquet"
    cells = gpd.GeoDataFrame({"cell_id": ["a"], "degenerate": [False]},
                             geometry=[shapely.box(0, 0, 1, 1)])  # fmt: skip
    with pytest.raises(RuntimeError), OutlineWriter(path) as writer:
        writer.add(outline_table("S1", cells, None))
        raise RuntimeError("stop")
    assert not path.exists() and not path.with_suffix(".parquet.partial").exists()


def test_steps_that_need_protein_are_not_needed_without_it(tmp_path, xenium_section):
    entry = {"id": "A", "transcriptomics": {"type": "xenium", "path": str(xenium_section.path)}}
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry]))
    decisions = {d.step: d for d in decide(config)}
    for step in ("qc-registration", "quantify", "agreement"):
        assert not decisions[step].needed and not decisions[step].run
        assert "no sample has" in decisions[step].reason
    assert unmet(config, "quantify") == "no sample has a protein image"
    assert "both" in unmet(config, "agreement")
    assert _ran(decide(config)) == {"inspect", "qc", "integrate", "report"}


def test_one_sample_with_protein_is_enough(tmp_path, xenium_section, protein_image, second_section):
    entries = [sample_entry("A", xenium_section, protein_image),
               {"id": "B", "transcriptomics": {"path": str(second_section.path)}}]  # fmt: skip
    config = load_config(write_config(tmp_path / "anzu.yaml", entries))
    assert all(d.needed for d in decide(config) if d.step not in ("structures", "proximity"))
    assert unmet(config, "agreement") is None
    assert unmet(config, "structures") == "no sample has structures"


def test_mark_not_run_replaces_earlier_results(config):
    results = config.output_dir / "results"
    results.mkdir(parents=True)
    (results / "quantify.json").write_text(json.dumps({"summaries": {"A": {}}}))
    (config.output_dir / "run.json").write_text(json.dumps({"steps": {"quantify": {}, "qc": {}}}))
    findings = mark_not_run(config, "quantify", "no sample has a protein image")
    assert findings[0].level == "info"
    written = json.loads((results / "quantify.json").read_text())
    assert written["not_run"] == "no sample has a protein image" and "summaries" not in written
    assert set(json.loads((config.output_dir / "run.json").read_text())["steps"]) == {"qc"}


def test_structures_rerun_only_the_structures_step(tmp_path, xenium_section, protein_image):
    entries = [sample_entry("A", xenium_section, protein_image)]
    config = load_config(write_config(tmp_path / "anzu.yaml", entries))
    _record_all(config)
    image = tmp_path / "abeta.ome.tif"
    image.write_bytes(b"0")
    data = config.model_dump(mode="json")
    data["samples"][0]["structures"] = [{"name": "plaques", "image": str(image), "channel": "Ab"}]
    with_structures = type(config).model_validate(data)
    # The other steps ignore the structure entries and their files.
    for step in ("quantify", "qc", "integrate"):
        assert fingerprint(with_structures, step) == fingerprint(config, step), step
    assert _ran(decide(with_structures)) == {"inspect", "structures", "proximity", "report"}
    # A structure setting changes only the structures step.
    data["structures"] = {"settings": {"plaques": {"stained_smooth_um": 5.0}}}
    changed = type(config).model_validate(data)
    assert fingerprint(changed, "structures") != fingerprint(with_structures, "structures")
    assert fingerprint(changed, "integrate") == fingerprint(config, "integrate")


def test_donor_changes_only_the_proximity_step(config):
    data = config.model_dump(mode="json")
    data["samples"][0]["donor"] = "D1"
    with_donor = type(config).model_validate(data)
    assert with_donor.samples[0].donor_id == "D1" and config.samples[0].donor_id == "A"
    for step in ("quantify", "qc", "integrate", "structures"):
        assert fingerprint(with_donor, step) == fingerprint(config, step), step
    assert fingerprint(with_donor, "proximity") != fingerprint(config, "proximity")


@pytest.mark.parametrize("formats", [["spatialdata"], ["seurat"], ["seurat", "spatialdata"]])
def test_structures_rerun_the_exports_but_not_integrate(
    tmp_path, xenium_section, protein_image, formats
):
    # The structures step writes its distance columns into anzu.h5mu itself, so the
    # exports, which read that file, rerun after it; the clustering does not.
    image = tmp_path / "abeta.ome.tif"
    image.write_bytes(b"0")
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = [{"name": "plaques", "image": str(image), "channel": "Ab"}]
    with_structures = load_config(write_config(tmp_path / "anzu.yaml", [entry],
                                               export={"formats": formats}))  # fmt: skip
    exports = {f"export-{name}" for name in formats}
    _record_all(with_structures)
    assert _ran(decide(with_structures)) == {"inspect", "report"}
    data = with_structures.model_dump(mode="json")
    data["structures"] = {"settings": {"plaques": {"stained_smooth_um": 5.0}}}
    changed = type(with_structures).model_validate(data)
    assert _ran(decide(changed)) == {"inspect", "structures", "proximity", "report"} | exports
    # Removing every structure clears the distance columns: the exports rerun too.
    data = with_structures.model_dump(mode="json")
    data["samples"][0]["structures"] = []
    without = type(with_structures).model_validate(data)
    decisions = {d.step: d for d in decide(without)}
    assert not decisions["structures"].needed and not decisions["proximity"].needed
    assert _ran(decide(without)) == {"inspect", "report"} | exports


def test_structure_settings_rerun_no_export_without_structures(config):
    other = _changed(config, export__formats=["seurat", "spatialdata"])
    _record_all(other)
    # A real run keeps no record of the steps it does not need (see mark_not_run).
    path = other.output_dir / "run.json"
    run = json.loads(path.read_text())
    for step in ("structures", "proximity"):
        del run["steps"][step]
    path.write_text(json.dumps(run))
    assert _ran(decide(other)) == {"inspect", "report"}
    changed = _changed(other, structures__settings={"plaques": {"stained_smooth_um": 5.0}})
    assert _ran(decide(changed)) == {"inspect", "report"}


def _touch(path):
    """Change a file's content and size, as replacing an input does."""
    path.write_bytes(path.read_bytes() + b"\n")


def _affine_entry(tmp_path, sample_id, xenium, protein_transform, structure_transform):
    """A sample whose protein image and structure image are each placed by a transform file."""
    for name in (f"protein_{sample_id}.ome.tif", f"abeta_{sample_id}.ome.tif",
                 protein_transform, structure_transform):  # fmt: skip
        (tmp_path / name).write_bytes(b"0")
    return {
        "id": sample_id,
        "transcriptomics": {"type": "xenium", "path": str(xenium.path)},
        "protein": {"image": str(tmp_path / f"protein_{sample_id}.ome.tif"),
                    "placement": "affine", "transform": str(tmp_path / protein_transform)},
        "structures": [{"name": "plaques", "image": str(tmp_path / f"abeta_{sample_id}.ome.tif"),
                        "channel": "Ab", "placement": "affine",
                        "transform": str(tmp_path / structure_transform)}],
    }  # fmt: skip


#: Every step of a run with structures and both exports.
ALL_STEPS = {"inspect", "qc-registration", "quantify", "qc", "structures", "agreement",
             "integrate", "proximity", "export-seurat", "export-spatialdata",
             "report"}  # fmt: skip
#: The steps that rerun when only a structure's input changed.
AFTER_STRUCTURES = {"inspect", "structures", "proximity", "export-seurat", "export-spatialdata",
                    "report"}  # fmt: skip


def test_a_file_shared_by_the_protein_image_and_a_structure_reruns_quantify(
    tmp_path, xenium_section
):
    # One registration often places both images, so both entries name the same transform.
    entry = _affine_entry(tmp_path, "A", xenium_section, "shared.csv", "shared.csv")
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry],
                                      export={"formats": ["seurat", "spatialdata"]}))  # fmt: skip
    _record_all(config)
    assert _ran(decide(config)) == {"inspect", "report"}
    _touch(tmp_path / "shared.csv")
    decisions = {d.step: d for d in decide(config)}
    assert decisions["quantify"].reason == "settings, inputs or anzu version changed"
    assert _ran(decisions.values()) == ALL_STEPS
    # A file only the structure uses still reruns only what reads the structures.
    _record_all(config)
    _touch(tmp_path / "abeta_A.ome.tif")
    assert _ran(decide(config)) == AFTER_STRUCTURES


def test_separate_files_of_a_structure_do_not_rerun_quantify(tmp_path, xenium_section):
    entry = _affine_entry(tmp_path, "A", xenium_section, "protein.csv", "structure.csv")
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry],
                                      export={"formats": ["seurat", "spatialdata"]}))  # fmt: skip
    _record_all(config)
    _touch(tmp_path / "structure.csv")
    assert _ran(decide(config)) == AFTER_STRUCTURES
    _record_all(config)
    _touch(tmp_path / "protein.csv")
    assert _ran(decide(config)) == ALL_STEPS


def test_an_image_shared_by_the_protein_and_a_structure_reruns_quantify(tmp_path, xenium_section):
    image = tmp_path / "protein.ome.tif"
    image.write_bytes(b"0")
    entry = {"id": "A", "transcriptomics": {"type": "xenium", "path": str(xenium_section.path)},
             "protein": {"image": str(image)},
             "structures": [{"name": "plaques", "image": str(image), "channel": "Ab"}],
    }  # fmt: skip
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry]))
    _record_all(config)
    assert _ran(decide(config)) == {"inspect", "report"}
    _touch(image)
    assert _ran(decide(config)) == ALL_STEPS - {"export-seurat", "export-spatialdata"}


def test_cell_outlines_shared_with_a_structure_rerun_quantify(tmp_path):
    # Without transcriptomics the cells are files too; here one file is both.
    for name in ("protein.ome.tif", "cells.geojson"):
        (tmp_path / name).write_bytes(b"0")
    outlines = str(tmp_path / "cells.geojson")
    entry = {"id": "A", "protein": {"image": str(tmp_path / "protein.ome.tif")},
             "cells": {"polygons": outlines},
             "structures": [{"name": "somata", "polygons": outlines}]}  # fmt: skip
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry]))
    _record_all(config)
    _touch(tmp_path / "cells.geojson")
    assert {"quantify", "qc", "structures", "integrate", "proximity"} <= _ran(decide(config))


@pytest.mark.parametrize("change", ["content", "time only"])
def test_a_protein_only_sample_reruns_when_its_cell_outlines_change(tmp_path, change):
    """Without transcriptomics the cells come from a file, which counts as an input.

    Unchanged, nothing reruns. A new version of the file (new content, or only a new
    modification time, as when the same cells are exported again) reruns the steps that
    measure the cells and those that follow.
    """
    for name in ("protein.ome.tif", "cells.geojson"):
        (tmp_path / name).write_bytes(b"0")
    outlines = tmp_path / "cells.geojson"
    entry = {"id": "A", "protein": {"image": str(tmp_path / "protein.ome.tif")},
             "cells": {"polygons": str(outlines)}}  # fmt: skip
    config = load_config(write_config(tmp_path / "anzu.yaml", [entry]))
    _record_all(config)
    assert _ran(decide(config)) == {"inspect", "report"}
    if change == "content":
        _touch(outlines)
    else:
        before = outlines.stat()
        os.utime(outlines, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        assert outlines.read_bytes() == b"0"
    decisions = {d.step: d for d in decide(config)}
    for step in ("quantify", "qc"):
        assert decisions[step].reason == "settings, inputs or anzu version changed", step
    assert _ran(decisions.values()) == {"inspect", "quantify", "qc", "integrate", "report"}


def test_a_file_shared_between_samples_reruns_quantify(tmp_path, xenium_section, second_section):
    # Sample A places its structure with the file that places the protein image of sample B.
    entries = [_affine_entry(tmp_path, "A", xenium_section, "a.csv", "b.csv"),
               _affine_entry(tmp_path, "B", second_section, "b.csv", "only_b.csv")]  # fmt: skip
    config = load_config(write_config(tmp_path / "anzu.yaml", entries))
    _record_all(config)
    assert _ran(decide(config)) == {"inspect", "report"}
    _touch(tmp_path / "b.csv")
    assert _ran(decide(config)) == ALL_STEPS - {"export-seurat", "export-spatialdata"}


#: Both exports, as step names.
EXPORTS = {"export-seurat", "export-spatialdata"}
#: The plan's reason for an export that still holds the distances of removed structures.
REMOVED = "made before the results of a step it depends on were removed: structures"
#: The plan's reason for a structures step that was stopped, or whose removal was.
INTERRUPTED = "it was stopped while it changed its results"


def _record_readable(config):
    """Like _record_all, with results files that the report can read (it skips them)."""
    _record_all(config)
    for path in (config.output_dir / "results").glob("*.json"):
        path.write_text(json.dumps({"not_run": "stand-in"}))


def _write_mudata(config, names):
    """Write an anzu.h5mu with distances of these structure names in its shared cell table."""
    cells = pd.DataFrame(index=["A:a-1", "A:b-1"])
    mdata = md.MuData({"rna": ad.AnnData(np.ones((2, 1)), obs=cells)})
    mdata.obs = cells.assign(**{f"{name}_{field}": [1.0, 2.0]
                                for name in names for field in DISTANCE_FIELDS})  # fmt: skip
    mdata.write(config.output_dir / "anzu.h5mu")


@pytest.fixture
def removed(tmp_path, xenium_section, protein_image):
    """A finished run with structures and both exports, whose structures are then removed.

    Returns the configurations with and without the structures. No step has run with the
    second one yet, and anzu.h5mu still has the distance columns.
    """
    image = tmp_path / "abeta.ome.tif"
    image.write_bytes(b"0")
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = [{"name": "plaques", "image": str(image), "channel": "Ab"}]
    before = load_config(write_config(tmp_path / "anzu.yaml", [entry],
                                      export={"formats": ["seurat", "spatialdata"]}))  # fmt: skip
    _record_readable(before)
    _write_mudata(before, ["plaques"])
    data = before.model_dump(mode="json")
    data["samples"][0]["structures"] = []
    return before, type(before).model_validate(data)


def _distances_left(config):
    """Whether any cell table of anzu.h5mu still has distance columns."""
    mdata = md.read_h5mu(config.output_dir / "anzu.h5mu")
    return any("_dist_um" in c for t in (mdata, *mdata.mod.values()) for c in t.obs)


def _run_all(monkeypatch, config, stop_at=None, how=None):
    """Run the pipeline with steps that only record themselves; return the steps that ran.

    ``how`` says what happens at the step ``stop_at``: "fail" (it records a failed check),
    "error" (its process stops and records nothing) or "kill" (anzu run itself is stopped).
    """
    ran = []

    def call(args):
        step = f"export-{args[5]}" if args[3] == "export" else args[3]
        ran.append(step)
        if step == stop_at and how == "kill":
            raise KeyboardInterrupt
        if step == stop_at and how == "error":
            return 3
        failed = step == stop_at
        record_step(config, step, 0.0, "fail" if failed else "pass")
        return int(failed)

    with monkeypatch.context() as patch:
        patch.setattr("anzu.pipeline.subprocess.call", call)
        run_pipeline(config, "anzu.yaml", echo=lambda line: None)
    return set(ran)


def _reasons(config):
    """The plan's reason for each step that runs, without the steps that always run."""
    return {d.step: d.reason for d in decide(config) if d.run and d.step not in
            ("inspect", "report")}  # fmt: skip


def test_exports_rerun_after_the_structures_step_alone_removed_the_distances(removed, monkeypatch):
    _, without = removed
    run_structures(without)  # `anzu structures` by itself
    assert not _distances_left(without)
    assert _reasons(without) == dict.fromkeys(EXPORTS, REMOVED)
    # Running it again neither loses nor repeats the sign.
    run_structures(without)
    assert _reasons(without) == dict.fromkeys(EXPORTS, REMOVED)
    assert _run_all(monkeypatch, without) == {"inspect"} | EXPORTS
    for _ in range(2):  # no endless reruns
        assert _run_all(monkeypatch, without) == {"inspect"}
    run_structures(without)
    assert _reasons(without) == {}


@pytest.mark.parametrize("how", ["fail", "error"])
def test_the_second_export_reruns_after_a_stop_in_the_first(removed, monkeypatch, how):
    _, without = removed
    for _ in range(2):  # the sign survives more than one stop
        ran = _run_all(monkeypatch, without, stop_at="export-seurat", how=how)
        assert ran == {"inspect", "export-seurat"}
        reasons = _reasons(without)
        assert set(reasons) == EXPORTS
        assert reasons["export-spatialdata"] == REMOVED
    assert _run_all(monkeypatch, without) == {"inspect"} | EXPORTS
    assert _run_all(monkeypatch, without) == {"inspect"}


def test_both_exports_rerun_after_a_run_killed_before_them(removed, monkeypatch):
    _, without = removed
    with pytest.raises(KeyboardInterrupt):
        _run_all(monkeypatch, without, stop_at="export-seurat", how="kill")
    assert not _distances_left(without)
    assert _reasons(without) == dict.fromkeys(EXPORTS, REMOVED)
    # Stopped again after the first export: only the other one is left.
    with pytest.raises(KeyboardInterrupt):
        _run_all(monkeypatch, without, stop_at="export-spatialdata", how="kill")
    assert _reasons(without) == {"export-spatialdata": REMOVED}
    assert _run_all(monkeypatch, without) == {"inspect", "export-spatialdata"}
    assert _run_all(monkeypatch, without) == {"inspect"}


@pytest.mark.parametrize("cleared", [False, True])
def test_a_crash_while_the_distances_are_removed_keeps_the_sign(removed, monkeypatch, cleared):
    from anzu.structure_distances import update_mudata

    _, without = removed

    def crash(path, table):
        if cleared:
            update_mudata(path, table)
        raise RuntimeError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr("anzu.structure_distances.update_mudata", crash)
        with pytest.raises(RuntimeError, match="stopped"):
            run_structures(without)
    assert _distances_left(without) is not cleared
    assert set(_reasons(without)) == EXPORTS
    # An export run by itself now may copy distances that are still there: it reruns too.
    record_step(without, "export-seurat", 0.0, "pass")
    assert set(_reasons(without)) == EXPORTS
    assert _run_all(monkeypatch, without) == {"inspect"} | EXPORTS
    assert not _distances_left(without)
    assert _run_all(monkeypatch, without) == {"inspect"}


def test_removed_structures_rerun_nothing_needlessly(removed, monkeypatch):
    _, without = removed
    # Removed in a run that finishes: the exports reran in it.
    assert _run_all(monkeypatch, without) == {"inspect"} | EXPORTS
    assert _reasons(without) == {}
    # An export made after the removal, in the same second, is up to date.
    _record_readable(without)
    run_structures(without)
    record_step(without, "export-seurat", 0.0, "pass")
    assert _reasons(without) == {"export-spatialdata": REMOVED}
    record_step(without, "export-spatialdata", 0.0, "pass")
    assert _reasons(without) == {}


def test_a_run_that_never_had_structures_reruns_no_export(config):
    other = _changed(config, export__formats=["seurat", "spatialdata"])
    _record_readable(other)
    path = other.output_dir / "run.json"
    run = json.loads(path.read_text())
    for step in ("structures", "proximity"):
        del run["steps"][step]
    path.write_text(json.dumps(run))
    run_structures(other)
    assert _reasons(other) == {}
    assert json.loads(path.read_text())["steps"] == run["steps"]


def test_structures_added_again_rerun_as_usual(removed, monkeypatch):
    before, without = removed
    run_structures(without)
    reasons = _reasons(before)
    assert set(reasons) == {"structures", "proximity"} | EXPORTS
    assert reasons["structures"] == "not run before"
    assert reasons["export-seurat"] == "a step it depends on reruns: structures"
    assert _run_all(monkeypatch, before) == {"inspect", "structures", "proximity"} | EXPORTS
    assert _run_all(monkeypatch, before) == {"inspect"}


def test_the_report_after_the_removal_shows_no_old_structures(removed):
    _, without = removed
    results = without.output_dir / "results"
    results.mkdir(exist_ok=True)
    (results / "structures.json").write_text(json.dumps({"rows": [], "findings": []}))
    run_structures(without)
    report = (without.output_dir / "report.html").read_text()
    assert "<li>Structures: no sample has structures.</li>" in report
    assert '<section id="structures">' not in report
    steps = json.loads((without.output_dir / "run.json").read_text())["steps"]
    assert "structures" not in steps and set(steps) >= EXPORTS


@pytest.mark.parametrize("cleared", [False, True])
def test_structures_restored_after_an_interrupted_removal_rerun(removed, monkeypatch, cleared):
    from anzu.structure_distances import update_mudata

    before, without = removed

    def crash(path, table):
        if cleared:
            update_mudata(path, table)
        raise RuntimeError("stopped")

    with monkeypatch.context() as patch:
        patch.setattr("anzu.structure_distances.update_mudata", crash)
        with pytest.raises(RuntimeError, match="stopped"):
            run_structures(without)
    # The structures record is still there and fits the restored configuration.
    reasons = _reasons(before)
    assert reasons == {
        "structures": INTERRUPTED,
        **dict.fromkeys(["proximity", *EXPORTS], "a step it depends on reruns: structures"),
    }
    assert _run_all(monkeypatch, before) == {"inspect", "structures", "proximity"} | EXPORTS
    assert _run_all(monkeypatch, before) == {"inspect"}


def test_one_structure_name_restored_after_a_stopped_removal_reruns(
    tmp_path, xenium_section, protein_image, monkeypatch
):
    # Unlike removing every structure (mark_not_run), removing one of two names leaves the
    # step to run as usual: it marks its record when it begins to change its results. Stopped
    # there and the name restored, the record fits the settings again, but the results do not.
    ring = [[30, 40], [40, 40], [40, 50], [30, 50], [30, 40]]
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = []
    for name in ("vessels", "spots"):
        path = tmp_path / f"{name}.geojson"
        path.write_text(json.dumps({
            "type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))  # fmt: skip
        entry["structures"].append({"name": name, "polygons": str(path)})
    before = load_config(write_config(tmp_path / "anzu.yaml", [entry],
                                      export={"formats": ["seurat", "spatialdata"]}))  # fmt: skip
    _record_readable(before)
    _write_mudata(before, ["vessels", "spots"])
    assert _reasons(before) == {}
    data = before.model_dump(mode="json")
    data["samples"][0]["structures"] = data["samples"][0]["structures"][:1]  # spots removed
    without = type(before).model_validate(data)

    def stop(self):
        raise RuntimeError("stopped")

    # Stopped at its first change of a structure file, right after it marked its record.
    with monkeypatch.context() as patch:
        patch.setattr(StructureFiles, "start", stop)
        with pytest.raises(RuntimeError, match="stopped"):
            run_structures(without)
    assert _reasons(before) == {
        "structures": INTERRUPTED,
        **dict.fromkeys(["proximity", *EXPORTS], "a step it depends on reruns: structures"),
    }
    assert _run_all(monkeypatch, before) == {"inspect", "structures", "proximity"} | EXPORTS
    assert _run_all(monkeypatch, before) == {"inspect"}


def test_distances_of_a_first_structures_run_that_stopped_are_removed(removed, monkeypatch):
    # It wrote them to anzu.h5mu but stopped before it recorded itself. An export run by
    # itself after that copied them, so the exports rerun once the structures are removed.
    _, without = removed
    path = without.output_dir / "run.json"
    run = json.loads(path.read_text())
    for step in ("structures", "proximity"):
        del run["steps"][step]
    path.write_text(json.dumps(run))
    assert _distances_left(without)
    assert set(_reasons(without)) == EXPORTS
    # Also when the structures step runs by itself first, or anzu run stops.
    run_structures(without)
    assert not _distances_left(without)
    assert _reasons(without) == dict.fromkeys(EXPORTS, REMOVED)
    assert _run_all(monkeypatch, without) == {"inspect"} | EXPORTS
    assert _run_all(monkeypatch, without) == {"inspect"}


@pytest.mark.parametrize("how", ["truncated", "only obs", "no shared table", "no modality table"])
@pytest.mark.parametrize("structures", [True, False])
def test_a_damaged_mudata_file_reruns_integrate(removed, monkeypatch, structures, how):
    config = removed[0] if structures else removed[1]
    path = config.output_dir / "anzu.h5mu"
    if not structures:  # an unchanged run without structures
        assert _run_all(monkeypatch, config) == {"inspect"} | EXPORTS
    with h5py.File(path, "r+") as f:
        if how == "no shared table":  # update_mudata stopped between removing and moving
            f.move("obs", "obs_anzu_new")
        elif how == "no modality table":  # the list of modalities is there, a table is not
            del f["mod/rna/obs"]
        elif how == "only obs":
            for key in [k for k in f if k != "obs"]:
                del f[key]
    if how == "truncated":
        path.write_bytes(path.read_bytes()[:5000])
    reasons = _reasons(config)
    assert reasons.pop("integrate") == "its output anzu.h5mu is damaged or incomplete"
    after = EXPORTS | ({"proximity"} if structures else set())
    assert reasons == dict.fromkeys(after, "a step it depends on reruns: integrate")
    decide(config, force=True)
    # The run gets past the damaged file (integrate only records itself here).
    assert _run_all(monkeypatch, config) == {"inspect", "integrate"} | after
    if not structures:
        (finding,) = [f for f in run_structures(config).findings if f.level == "warn"]
        assert "anzu.h5mu" in finding.message and "damaged" in finding.message


def test_a_mudata_file_that_cannot_be_opened_stops_the_plan(removed, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError(13, "denied")

    monkeypatch.setattr("h5py.File", refuse)
    with pytest.raises(PermissionError):
        decide(removed[0])
