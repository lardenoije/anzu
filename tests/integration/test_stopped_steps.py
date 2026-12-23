"""Steps that are stopped after they changed some of their results.

Each step is stopped halfway under other settings, and the earlier settings are restored. Its
record in run.json then fits the settings again, but some of its results do not, so the step
and the steps that read its results must rerun.
"""

import json
import shutil
from pathlib import Path

import h5py
import mudata as md
import pandas as pd
import pytest
import yaml
from tests.conftest import sample_entry, write_config
from tests.integration.test_structures_changed import _anzu, _run
from typer.testing import CliRunner

from anzu import outputs
from anzu.cli import app
from anzu.config import load_config
from anzu.outputs import file_identity
from anzu.pipeline import OUTPUT, decide

runner = CliRunner()

EXPORTS = {"export-seurat", "export-spatialdata"}
STOPPED = "it was stopped while it changed its results"
DAMAGED = "its output anzu.h5mu is damaged or incomplete"


class _StoppedError(Exception):
    """Stands for an interruption."""


@pytest.fixture(scope="module")
def first_run(tmp_path_factory, xenium_section, protein_image):
    """A finished run of every step, with a structure given as outlines and both exports."""
    folder = tmp_path_factory.mktemp("stopped")
    ring = [[30, 40], [40, 40], [40, 50], [30, 50], [30, 40]]
    (folder / "vessels.geojson").write_text(json.dumps({
        "type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))  # fmt: skip
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = [{"name": "vessels", "polygons": str(folder / "vessels.geojson")}]
    config = write_config(
        folder / "anzu.yaml", [entry],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.5, "n_sample_tiles": 5},
            "registration": {"tile_um": 50}},
        integration={"n_pcs_rna": 8, "n_pcs_protein": 4},
        marker_pairs=[{"gene": "PTPRC", "protein": "CD45"}],
        structures={"tissue": {"min_area_um2": 2000, "keep_holes_below_um2": 500}},
        # Without R, the export still writes the tables the Seurat object is built from.
        export={"formats": ["seurat", "spatialdata"], "rscript": "no-such-Rscript"},
    )  # fmt: skip
    _anzu("run", config)
    return folder


@pytest.fixture
def config(first_run, tmp_path):
    """A copy of the finished run, to change."""
    shutil.copytree(first_run, tmp_path / "study")
    path = tmp_path / "study" / "anzu.yaml"
    _change(path, "output_dir", str(path.parent / "out"))
    return path


def _change(config, dotted, value):
    """Change one setting in the configuration file."""
    data = yaml.safe_load(config.read_text())
    *parents, last = dotted.split(".")
    target = data
    for parent in parents:
        target = target.setdefault(parent, {})
    target[last] = value
    config.write_text(yaml.safe_dump(data))


def _plan(config):
    """The plan's reason for each step that runs, without the steps that always run."""
    return {d.step: d.reason for d in decide(load_config(config))
            if d.run and d.step not in ("inspect", "report")}  # fmt: skip


def _command(step):
    """The command-line arguments that run one step."""
    return ["export", "--to", step.removeprefix("export-")] if "export" in step else [step]


def _stop(config, monkeypatch, step, target):
    """Run one step, stopped when it calls the function ``target``."""

    def stop(*args, **kwargs):
        raise _StoppedError

    with monkeypatch.context() as patch:
        patch.setattr(target, stop)
        result = runner.invoke(app, [*_command(step), str(config)])
    assert isinstance(result.exception, _StoppedError), result.output


def _files(config):
    """Size and time of every output file that a step may only change once it is marked."""
    out = config.parent / "out"
    # Every step inspects the inputs first, and a partial file is not a result yet.
    return {str(p.relative_to(out)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in out.rglob("*") if p.is_file() and p != out / "results" / "inputs.json"
            and ".partial" not in str(p.relative_to(out))}  # fmt: skip


def _stop_at_the_mark(config, monkeypatch, step):
    """Run one step up to its first mark, and check that it has not changed any output yet."""
    before = _files(config)

    def stop(config, marked, by):
        assert marked == step
        raise _StoppedError

    with monkeypatch.context() as patch:
        patch.setattr(outputs, "_mark", stop)
        result = runner.invoke(app, [*_command(step), str(config)])
    assert isinstance(result.exception, _StoppedError), f"{step} is not marked: {result.output}"
    assert _files(config) == before


@pytest.mark.parametrize("step", OUTPUT)
def test_every_step_is_marked_before_it_changes_an_output(config, monkeypatch, step):
    _stop_at_the_mark(config, monkeypatch, step)


#: Per step: the setting changed, the function at which the step is stopped, an output it has
#: changed by then, and the steps that must follow when it reruns.
STOPS = {
    "qc-registration": ("qc.registration.tile_um", 40, "anzu.steps.plot_shift_map",
                        "tables/registration_tiles.csv", set()),
    "quantify": ("quantify.median", True, "anzu.steps.plot_channel_distributions",
                 "tables/protein_mean.parquet",
                 {"qc", "agreement", "integrate", "proximity"} | EXPORTS),
    "qc": ("rna.filters.min_counts", 12, "anzu.steps.plot_coverage_map",
           "tables/boundaries.parquet", {"agreement", "integrate", "proximity"} | EXPORTS),
    "agreement": ("agreement.n_bootstrap", 50, "anzu.steps.plot_fold_enrichment",
                  "tables/agreement.csv", set()),
    "integrate": ("integration.leiden_resolution.rna", 0.3, "anzu.steps.plot_umaps",
                  "anzu.h5mu", {"proximity"} | EXPORTS),
    # Before anzu.h5mu is written: its tables are already those of the other settings.
    "integrate before anzu.h5mu": ("integration.leiden_resolution.rna", 0.3,
                                   "anzu.steps.write_mudata", "tables/clusters.parquet",
                                   {"proximity"} | EXPORTS),
    # It starts by deleting its figures.
    "proximity": ("proximity.min_expected", 7, "anzu.steps._clusterings", "figures", set()),
    "export-seurat": ("export.rscript", "other-Rscript", "anzu.export.write_outlines_h5",
                      "export/seurat/rna.h5ad", set()),
    "export-spatialdata": ("export.image_um", 2.0, "anzu.export.write_json",
                           "anzu_spatialdata.zarr", set()),
}  # fmt: skip


@pytest.mark.parametrize("case", STOPS)
def test_a_step_stopped_halfway_reruns_when_the_settings_are_restored(config, monkeypatch, case):
    dotted, value, target, output, followers = STOPS[case]
    step = case.split()[0]
    settings = config.read_text()
    path = config.parent / "out" / output
    before = file_identity(path)
    assert _plan(config) == {}
    _change(config, dotted, value)
    assert step in _plan(config)
    _stop(config, monkeypatch, step, target)
    assert file_identity(path) != before  # results of the other settings
    config.write_text(settings)

    plan = _plan(config)
    assert plan.pop(step, "skipped") == STOPPED
    assert set(plan) == followers
    assert all(reason.startswith("a step it depends on reruns: ") for reason in plan.values())
    # Once the step finishes, it does not rerun again.
    _anzu(*_command(step), config)
    assert step not in _plan(config)


#: Ways to end early, with a failed check or a warning as the only result.
EARLY = {
    "agreement": ("marker_pairs", None),
    "integrate": (None, "tables/cells.parquet"),
    "export-seurat": (None, "tables/boundaries.parquet"),
    "export-spatialdata": (None, "tables/boundaries.parquet"),
}


@pytest.mark.parametrize("step", EARLY)
def test_a_step_stopped_after_writing_a_failed_check_reruns(config, monkeypatch, step):
    setting, missing = EARLY[step]
    settings = config.read_text()
    out = config.parent / "out"
    if setting:
        _change(config, setting, [])
    else:
        (out / missing).rename(out / "aside")
    _stop_at_the_mark(config, monkeypatch, step)
    results = out / "results" / f"{'export' if 'export' in step else step}.json"
    before = results.read_text()
    where = "export" if "export" in step else "steps"
    _stop(config, monkeypatch, step, f"anzu.{where}.record_step")
    assert results.read_text() != before
    config.write_text(settings)
    if missing:
        (out / "aside").rename(out / missing)
    assert _plan(config).get(step) == STOPPED


@pytest.mark.parametrize("moment", ["removing", "renaming"])
def test_a_spatialdata_export_stopped_while_it_replaces_the_store_reruns(
    config, monkeypatch, moment
):
    store = config.parent / "out" / OUTPUT["export-spatialdata"]
    rmtree, rename = shutil.rmtree, Path.rename

    def stop_removing(path, **kwargs):
        if Path(path) == store:
            rmtree(store / "tables")
            raise _StoppedError
        rmtree(path, **kwargs)

    def stop_renaming(self, target):
        if Path(target) == store:
            raise _StoppedError
        return rename(self, target)

    with monkeypatch.context() as patch:
        if moment == "removing":
            patch.setattr(shutil, "rmtree", stop_removing)
        else:
            patch.setattr(Path, "rename", stop_renaming)
        result = runner.invoke(app, ["export", "--to", "spatialdata", str(config)])
    assert isinstance(result.exception, _StoppedError), result.output
    reason = STOPPED if moment == "removing" else "its output anzu_spatialdata.zarr is missing"
    assert _plan(config) == {"export-spatialdata": reason}
    _anzu("export", "--to", "spatialdata", config)
    assert (store / "tables").is_dir()
    assert _plan(config) == {}


#: Per step: a function it calls before it changes any output.
BEFORE_CHANGES = {
    "qc-registration": "anzu.steps.check_registration",
    "quantify": "anzu.steps.quantify_sample",
    "qc": "anzu.steps.check_channels",
    "agreement": "anzu.steps.agreement_table",
    "integrate": "anzu.steps.compare_clusterings",
    "proximity": "anzu.steps.inspect_inputs",
    "export-seurat": "anzu.export.modality_tables",
    "export-spatialdata": "anzu.export.modality_tables",
}


@pytest.mark.parametrize("step", BEFORE_CHANGES)
def test_a_step_stopped_before_it_changes_anything_does_not_rerun(config, monkeypatch, step):
    record = config.parent / "out" / "run.json"
    before = record.read_text()
    _stop(config, monkeypatch, step, BEFORE_CHANGES[step])
    assert record.read_text() == before
    assert _plan(config) == {}


def test_a_stopped_export_keeps_rerunning_after_the_structures_were_removed(config, monkeypatch):
    """The sign set when the structures were removed is not lost, and is cleared in the end."""
    data = yaml.safe_load(config.read_text())
    data["samples"][0]["structures"] = []
    config.write_text(yaml.safe_dump(data))
    _anzu("structures", config)
    assert set(_plan(config)) == EXPORTS
    _stop(config, monkeypatch, "export-seurat", "anzu.export.write_outlines_h5")
    plan = _plan(config)
    assert set(plan) == EXPORTS and plan["export-seurat"] == STOPPED
    assert _run(config) == EXPORTS
    assert _run(config) == set()


def _damage_a_column(path):
    """Overwrite the values of one column of the shared cell table, which the plan cannot see."""
    with h5py.File(path, "r") as f:
        chunk = f["obs/centroid_x_um"].id.get_chunk_info(0)
    with path.open("r+b") as file:
        file.seek(chunk.byte_offset)
        file.write(b"\xff" * chunk.size)


@pytest.mark.parametrize("removed", [False, True])
def test_damage_inside_a_column_reruns_integrate_in_the_next_run(config, removed):
    path = config.parent / "out" / OUTPUT["integrate"]
    before = md.read_h5mu(path).obs
    _damage_a_column(path)
    assert _plan(config) == {}  # the plan reads only the column names
    if removed:
        data = yaml.safe_load(config.read_text())
        data["samples"][0]["structures"] = []
        config.write_text(yaml.safe_dump(data))
        before = before[[c for c in before if not c.startswith("vessels_")]]
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 0, result.output
    assert "anzu.h5mu is damaged or incomplete" in " ".join(result.output.split())
    plan = _plan(config)
    assert plan.get("integrate") == DAMAGED
    after = EXPORTS if removed else {"proximity"} | EXPORTS
    assert set(plan) == {"integrate"} | after
    assert _run(config) == {"integrate"} | after
    pd.testing.assert_frame_equal(md.read_h5mu(path).obs[list(before)], before)
    assert _run(config) == set()


@pytest.mark.parametrize("step", ["proximity", "export-seurat", "export-spatialdata"])
def test_damage_that_only_a_later_step_meets_reruns_integrate(config, step):
    """The structures step does not run, so it cannot find the damage first."""
    path = config.parent / "out" / OUTPUT["integrate"]
    _damage_a_column(path)
    dotted, value, *_ = STOPS[step]
    if step == "export-seurat":
        value = "another-missing-Rscript"
    _change(config, dotted, value)
    assert set(_plan(config)) == {step}
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.output
    run = json.loads((config.parent / "out" / "run.json").read_text())
    assert run["last_run"]["stopped_at"] == step
    assert run["steps"][step]["worst_finding"] == "fail"  # a check, not a crash
    assert _plan(config)["integrate"] == DAMAGED
    assert _run(config) == {"integrate", "proximity"} | EXPORTS
    assert _run(config) == set()


@pytest.mark.parametrize(
    ("target", "command"),
    [("h5py.File", ["proximity"]), ("mudata.read_h5mu", ["export", "--to", "seurat"])],
)
def test_an_error_that_is_not_damage_is_passed_on(config, monkeypatch, target, command):
    """For example no permission or a lock: the file may be fine, so integrate is not marked."""
    error = PermissionError(13, "denied")

    def refuse(*args, **kwargs):
        raise error

    record = config.parent / "out" / "run.json"
    with monkeypatch.context() as patch:
        patch.setattr(target, refuse)
        result = runner.invoke(app, [*command, str(config)])
    assert result.exception is error
    steps = json.loads(record.read_text())["steps"]
    assert "outdated_by" not in steps["integrate"]


def test_an_export_by_itself_reports_an_empty_mudata_file(config):
    (config.parent / "out" / OUTPUT["integrate"]).write_bytes(b"")
    result = runner.invoke(app, ["export", "--to", "seurat", str(config)])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit), result.exception
    assert "anzu.h5mu is damaged or incomplete" in " ".join(result.output.split())
