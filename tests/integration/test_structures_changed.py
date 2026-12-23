"""Structures removed or renamed after a full run that had them from the start.

The distances of names that are no longer configured must leave anzu.h5mu (the shared cell
table and those of the modalities) and both exports, without clustering again.
"""

import json
import os
import shutil

import anndata as ad
import mudata as md
import pandas as pd
import pytest
import spatialdata as sd
import yaml
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu import steps
from anzu.cli import app
from anzu.config import load_config
from anzu.pipeline import decide
from anzu.structure_distances import DISTANCE_FIELDS, update_mudata
from anzu.structure_files import RECORD_NAME

runner = CliRunner()

EXPORTS = {"export-seurat", "export-spatialdata"}


def _anzu(*args):
    """Run an anzu command that must succeed."""
    result = runner.invoke(app, [str(a) for a in args])
    assert result.exit_code == 0, result.output


def _run(config, *options):
    """Run `anzu run`; return the steps that ran, without inspect and report."""
    _anzu("run", config, *options)
    run = json.loads((config.parent / "out" / "run.json").read_text())
    ran = {r["step"] for r in run["last_run"]["steps"] if r["action"] == "ran"}
    return ran - {"inspect", "report"}


def _distances(config):
    """The distance columns of every cell table of the results, by table."""
    out = config.parent / "out"
    mdata = md.read_h5mu(out / "anzu.h5mu")
    tables = {"shared": mdata.obs} | {f"mod/{m}": a.obs for m, a in mdata.mod.items()}
    seurat = out / "export" / "seurat"
    tables |= {f"seurat/{m}": ad.read_h5ad(seurat / f"{m}.h5ad").obs for m in mdata.mod}
    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    tables |= {f"spatialdata/{m}": t.obs for m, t in sdata.tables.items()}
    assert len(tables) == 7
    # Anywhere in the name, so copies with a modality as prefix count too.
    return {k: {c for c in t if c.endswith(DISTANCE_FIELDS)} for k, t in tables.items()}


def _expected(*names):
    """What :func:`_distances` gives when only these structure names are configured."""
    columns = {f"{name}_{field}" for name in names for field in DISTANCE_FIELDS}
    exports = [f"{e}/{m}" for e in ("seurat", "spatialdata") for m in ("rna", "protein")]
    return {"mod/rna": set(), "mod/protein": set()} | dict.fromkeys(["shared", *exports], columns)


def _rename(config, names):
    """Give the structures of the sample these names; those without a new name are removed."""
    data = yaml.safe_load(config.read_text())
    entries = data["samples"][0]["structures"]
    data["samples"][0]["structures"] = [{**e, "name": names[e["name"]]} for e in entries
                                        if e["name"] in names]  # fmt: skip
    config.write_text(yaml.safe_dump(data))


@pytest.fixture(scope="module")
def first_run(tmp_path_factory, xenium_section, protein_image):
    """A finished first run with two structure names, given as outlines, and both exports."""
    folder = tmp_path_factory.mktemp("first")
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = []
    for name, x in (("vessels", 30), ("spots", 70)):
        ring = [[x, 40], [x + 10, 40], [x + 10, 50], [x, 50], [x, 40]]
        (folder / f"{name}.geojson").write_text(json.dumps({
            "type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))  # fmt: skip
        entry["structures"].append({"name": name, "polygons": str(folder / f"{name}.geojson")})
    config = write_config(
        folder / "anzu.yaml", [entry],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5},
            "registration": {"tile_um": 50}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4},
        structures={"tissue": {"min_area_um2": 2000, "keep_holes_below_um2": 500}},
        # Without R, the export still writes the tables the Seurat object is built from.
        export={"formats": ["seurat", "spatialdata"], "rscript": "no-such-Rscript"},
    )  # fmt: skip
    _anzu("run", config)
    return folder


@pytest.fixture
def config(first_run, tmp_path):
    """A copy of the finished first run, to change."""
    shutil.copytree(first_run, tmp_path / "study")
    path = tmp_path / "study" / "anzu.yaml"
    data = yaml.safe_load(path.read_text())
    data["output_dir"] = str(path.parent / "out")
    path.write_text(yaml.safe_dump(data))
    return path


def test_the_distances_are_in_the_shared_table_and_the_exports(config):
    assert _distances(config) == _expected("vessels", "spots")
    assert _run(config) == set()


@pytest.mark.parametrize(
    ("names", "ran"),
    [
        ({}, EXPORTS),
        ({"vessels": "arteries", "spots": "spots"}, {"structures", "proximity"} | EXPORTS),
        ({"vessels": "vessels"}, {"structures", "proximity"} | EXPORTS),
    ],
    ids=["all removed", "one renamed", "one removed"],
)
def test_names_no_longer_configured_leave_the_results(config, names, ran):
    _rename(config, names)
    assert _run(config) == ran  # integrate does not rerun
    assert _distances(config) == _expected(*names.values())
    assert _run(config) == set()


class _StoppedError(Exception):
    """Stands for an interruption."""


def _stopped_structures(config, monkeypatch, after_update):
    """Run `anzu structures`, stopped just before or after it updates anzu.h5mu."""

    def stop(path, table):
        if after_update:
            update_mudata(path, table)
        raise _StoppedError

    with monkeypatch.context() as patch:
        patch.setattr("anzu.steps.update_mudata", stop)
        result = runner.invoke(app, ["structures", str(config)])
    assert isinstance(result.exception, _StoppedError)


@pytest.mark.parametrize("after_update", [False, True])
def test_earlier_structures_restored_after_a_stop_rerun(config, monkeypatch, after_update):
    """The step's record fits the restored settings, but its results are of the others.

    The outlines file is moved and the step stopped; then the earlier file is restored. (One
    of two structure names removed and restored after a stop is covered by the unit test
    test_one_structure_name_restored_after_a_stopped_removal_reruns, and every name removed
    by test_structures_restored_after_an_interrupted_removal_rerun.)
    """
    outlines = config.parent / "vessels.geojson"
    data = yaml.safe_load(config.read_text())
    data["samples"][0]["structures"][0]["polygons"] = str(outlines)
    config.write_text(yaml.safe_dump(data))
    _run(config)
    settings, original, when = config.read_text(), outlines.read_text(), outlines.stat()
    shared = md.read_h5mu(config.parent / "out" / "anzu.h5mu").obs
    outlines.write_text(original.replace("30", "10").replace("40", "20"))
    _stopped_structures(config, monkeypatch, after_update)
    stopped = md.read_h5mu(config.parent / "out" / "anzu.h5mu").obs
    assert stopped.equals(shared) is not after_update
    config.write_text(settings)
    outlines.write_text(original)
    os.utime(outlines, ns=(when.st_atime_ns, when.st_mtime_ns))  # as restoring a copy does

    assert _run(config) == {"structures", "proximity"} | EXPORTS
    run = json.loads((config.parent / "out" / "run.json").read_text())
    (reason,) = [r["reason"] for r in run["last_run"]["steps"] if r["step"] == "structures"]
    assert reason == "it was stopped while it changed its results"
    pd.testing.assert_frame_equal(md.read_h5mu(config.parent / "out" / "anzu.h5mu").obs, shared)
    assert _distances(config) == _expected("vessels", "spots")
    assert _run(config) == set()


def test_a_first_structures_run_that_stops_leaves_no_record(config, monkeypatch):
    """Without run.json, and so without a record, the step is simply not run yet."""
    path = config.parent / "out" / "run.json"
    path.unlink()
    _stopped_structures(config, monkeypatch, after_update=True)
    assert not path.exists()


def test_a_damaged_mudata_file_is_made_again(config):
    """As an interrupted integrate leaves it; the structures step comes before integrate."""
    path = config.parent / "out" / "anzu.h5mu"
    before = md.read_h5mu(path).obs
    path.write_bytes(path.read_bytes()[:100_000])
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 0, result.output
    assert "anzu.h5mu is damaged or incomplete" in " ".join(result.output.split())
    assert _run(config) == {"integrate", "proximity"} | EXPORTS
    assert set(md.read_h5mu(path).obs) == set(before)
    assert _distances(config) == _expected("vessels", "spots")
    assert _run(config) == set()


def _structures_reason(config):
    """Why the structures step ran in the last `anzu run`."""
    run = json.loads((config.parent / "out" / "run.json").read_text())
    (reason,) = [r["reason"] for r in run["last_run"]["steps"] if r["step"] == "structures"]
    return reason


def _plan(config):
    """The steps that `anzu run` would run, without inspect and report, and their reasons."""
    return {d.step: d.reason for d in decide(load_config(config))
            if d.run and d.step not in ("inspect", "report")}  # fmt: skip


MASK = "structures/masks/A_vessels.ome.tif"
LABELS = "structures/masks/A_vessels_labels.ome.tif"
OUTLINES = "structures/vessels.geojson"
NEW_MASK = "structures/masks/A_vessels_new.ome.tif"


def test_anzu_run_recovers_from_edited_and_deleted_files(config):
    """All in one test, since each run of the steps takes long."""
    out = config.parent / "out"
    summary = (out / "tables" / "structure_regions.csv").read_text()
    again = {"structures", "proximity"} | EXPORTS
    edited = {}
    for name in (MASK, LABELS, OUTLINES):
        content = (out / name).read_bytes()
        for change in ("edited", "deleted"):
            if change == "edited":
                (out / name).write_bytes(content + b"\n")
            else:
                (out / name).unlink()
            plan = _plan(config)
            assert set(plan) == again and plan["structures"].startswith(f"{name} ")
            (out / name).write_bytes(content)
            assert _plan(config) == {}
    for name in (MASK, OUTLINES):
        (out / name).write_bytes(b"edited")
        edited[name] = b"edited"
    (out / LABELS).unlink()
    assert _run(config) == again
    assert _structures_reason(config).startswith(f"{MASK} changed after")
    assert _run(config) == set()
    assert {name: (out / name).read_bytes() for name in edited} == edited
    assert (out / LABELS).is_file()
    assert (out / "tables" / "structure_regions.csv").read_text() == summary
    # The _new file is deleted: made again. The edited original is deleted: nothing to do.
    (out / NEW_MASK).unlink()
    plan = _plan(config)
    assert set(plan) == again and plan["structures"].startswith(f"{NEW_MASK} is missing")
    assert _run(config) == again
    (out / MASK).unlink()
    assert _run(config) == set()
    assert (out / OUTLINES).read_bytes() == b"edited"


@pytest.mark.parametrize("damage", [None, "{"])
def test_anzu_run_recovers_from_a_missing_or_unreadable_record(config, damage):
    out = config.parent / "out"
    mask = (out / MASK).read_bytes()
    if damage is None:
        (out / RECORD_NAME).unlink()
    else:
        (out / RECORD_NAME).write_text(damage)
    assert _run(config) == {"structures", "proximity"} | EXPORTS
    assert RECORD_NAME in _structures_reason(config)
    assert (out / MASK).read_bytes() == mask and (out / NEW_MASK).is_file()
    assert _run(config) == set()


def test_files_that_no_later_step_reads_rerun_nothing(config):
    out = config.parent / "out"
    curation, editing = out / "structures" / "curation", out / "structures" / "editing"
    (curation / "A_vessels.csv").write_text("edited")
    (curation / "A_spots.csv").unlink()
    (editing / "A_vessels.geojson").write_text("edited")
    (editing / "A_spots.geojson").unlink()
    figures = sorted((out / "figures").glob("structures_*"))
    figures[0].write_text("edited")
    figures[1].unlink()
    (out / "structures" / "masks" / "mine.ome.tif").write_text("mine")
    assert _plan(config) == {}
    # The outlines are read by the SpatialData export only.
    data = yaml.safe_load(config.read_text())
    (out / OUTLINES).unlink()
    assert "structures" in _plan(config)
    config.write_text(yaml.safe_dump({**data, "export": {**data["export"],
                                                         "formats": ["seurat"]}}))  # fmt: skip
    assert _plan(config) == {}


def test_an_edited_file_of_removed_structures_reruns_nothing(config):
    _rename(config, {})
    assert _run(config) == EXPORTS
    (config.parent / "out" / MASK).write_bytes(b"edited")
    (config.parent / "out" / LABELS).unlink()
    assert _run(config) == set()


def test_an_edit_during_a_stopped_or_failed_run_is_recovered_from(config, monkeypatch):
    """Together with the other reasons to rerun, and with --from a later step."""
    out = config.parent / "out"
    (out / MASK).write_bytes(b"edited")
    from_proximity = {d.step for d in decide(load_config(config), from_step="proximity") if d.run}
    assert "structures" in from_proximity
    _stopped_structures(config, monkeypatch, after_update=True)
    (out / NEW_MASK).write_bytes(b"edited too")
    assert _run(config) == {"structures", "proximity"} | EXPORTS
    assert _run(config) == set()
    assert (out / MASK).read_bytes() == b"edited"
    assert (out / NEW_MASK).read_bytes() == b"edited too"
    # Edited after the structures step finished, before proximity read it.
    current = out / "structures" / "masks" / "A_vessels_new2.ome.tif"
    current.write_bytes(b"edited as well")
    result = runner.invoke(app, ["proximity", str(config)])
    assert result.exit_code == 1, result.output
    assert _run(config, "--from", "export-seurat") == {"structures", "proximity"} | EXPORTS
    assert _run(config) == set()
    assert current.read_bytes() == b"edited as well"


@pytest.mark.parametrize("record", [True, False])
def test_a_later_step_by_itself_fails_on_a_deleted_file(config, record):
    """The export used to leave the outlines out without a message, proximity the sample."""
    out = config.parent / "out"
    if record:
        for name in (MASK, OUTLINES):
            (out / name).unlink()
        messages = {"proximity": f"{MASK} is missing", "export": f"{OUTLINES} is missing"}
    else:
        (out / RECORD_NAME).unlink()
        messages = dict.fromkeys(["proximity", "export"],
                                 f"no record of the structures step ({RECORD_NAME})")  # fmt: skip
    for command in (["proximity"], ["export", "--to", "spatialdata"]):
        result = runner.invoke(app, [*command, str(config)])
        assert result.exit_code == 1, result.output
        output = " ".join(result.output.split())
        assert messages[command[0]] in output and "Run anzu structures first" in output
    # The store of the earlier export is not replaced by one without the outlines.
    assert set(sd.read_zarr(out / "anzu_spatialdata.zarr").shapes) >= {"A_vessels", "A_spots"}


def test_the_export_says_which_outlines_the_structures_step_did_not_write(config):
    """A name that was added after the structures step ran."""
    _rename(config, {"vessels": "arteries", "spots": "spots"})
    result = runner.invoke(app, ["export", "--to", "spatialdata", str(config)])
    assert result.exit_code == 0, result.output
    results = json.loads((config.parent / "out" / "results" / "export.json").read_text())
    warnings = [f for f in results["findings"] if f["level"] == "warn"
                and f["export"] == "spatialdata"]  # fmt: skip
    assert [f["sample"] for f in warnings] == ["A"]
    assert "arteries: left out" in warnings[0]["message"]


#: Functions at which the structures step is stopped: before it wrote any file, between the
#: files of the two names, and when all label images but no outlines are written.
STOPS = {"first mask": ("write_masks", 1), "second mask": ("write_masks", 2),
         "outlines": ("_write_object_tables", 1)}  # fmt: skip


@pytest.mark.parametrize("first", [False, True], ids=["later run", "first run"])
@pytest.mark.parametrize("stop", STOPS)
def test_later_steps_refuse_a_stopped_structures_run(config, monkeypatch, stop, first):
    """Its files are incomplete: the export replaced a good store by one without outlines."""
    out = config.parent / "out"
    if first:  # then run.json has no record of the step that could be marked
        path = out / "run.json"
        run = json.loads(path.read_text())
        del run["steps"]["structures"]
        path.write_text(json.dumps(run))
    name, number = STOPS[stop]
    original, calls = getattr(steps, name), []

    def stop_at(*args):
        calls.append(name)
        if len(calls) == number:
            raise _StoppedError
        return original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(steps, name, stop_at)
        result = runner.invoke(app, ["structures", str(config)])
    assert isinstance(result.exception, _StoppedError)
    store = out / "anzu_spatialdata.zarr"
    before = {p: p.stat().st_mtime_ns for p in store.rglob("*")}
    for command in (["export", "--to", "spatialdata"], ["proximity"]):
        result = runner.invoke(app, [*command, str(config)])
        assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.output
        output = " ".join(result.output.split())
        assert "the structures step has not finished. Run anzu structures first" in output
    assert {p: p.stat().st_mtime_ns for p in store.rglob("*")} == before
    assert not (out / "tables" / "proximity_summary.csv").exists()
    _anzu("structures", config)
    _anzu("export", "--to", "spatialdata", config)
    assert set(sd.read_zarr(store).shapes) >= {"A_vessels", "A_spots"}
    _anzu("proximity", config)


def test_anzu_run_replaces_a_mask_that_cannot_be_opened(config):
    mask = config.parent / "out" / MASK
    content = mask.read_bytes()
    mask.chmod(0)
    try:
        assert _run(config) == {"structures", "proximity"} | EXPORTS
        assert _structures_reason(config) == f"{MASK} cannot be read (Permission denied)"
        assert _run(config) == set()
    finally:
        mask.chmod(0o600)
    assert mask.read_bytes() == content


def test_the_structures_step_by_itself_removes_left_folders(config):
    left = config.parent / "out" / "figures" / ".anzu_tmp_a"
    left.mkdir()
    (left / ".lock").touch()
    _anzu("structures", config)
    assert not left.exists()


def test_a_killed_run_leaves_no_temporary_folders_after_the_next(config):
    """Also when no sample has structures any more, so that neither step runs."""
    out = config.parent / "out"
    folders = [out / "structures" / ".anzu_tmp_a", out / "figures" / ".anzu_tmp_b"]
    for keep_structures in (False, True):
        for path in folders:
            path.mkdir()
            (path / ".lock").touch()
            (path / "mask.ome.tif").write_text("large")
        if keep_structures:
            _anzu("proximity", config)
        else:
            settings = config.read_text()
            _rename(config, {})
            _run(config)
        assert not [p for p in folders if p.exists()]
        if not keep_structures:
            config.write_text(settings)
            _run(config)
