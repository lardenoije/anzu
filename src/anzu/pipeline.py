"""The full run: every step in order, skipping steps whose inputs and settings are unchanged.

``anzu run CONFIG`` runs inspect, qc-registration, quantify, qc, structures, agreement,
integrate, proximity, the exports listed in ``export.formats``, and finally rebuilds the
report. Each step records a fingerprint in ``run.json`` (:func:`anzu.outputs.fingerprint`): the anzu
version, the settings the step reads (including those of the steps before it) and the
name, size and modification time of the input files. A step is skipped when its
fingerprint is unchanged, its last run had no failed check and its main output exists. It
reruns when:

- its settings or inputs changed, or anzu was updated;
- it never ran, failed last time, or its output is missing (for integrate, also damaged);
- a step whose outputs it reads was rerun in this run, or ran by itself after it (for example
  ``anzu quantify`` after ``anzu qc``, which then had no protein values to filter on);
- results it read were removed after it ran (the distances to structures, when no sample has
  structures any more);
- it was stopped while it changed its results, also when the earlier settings are restored;
- for structures: a file that a later step of this run reads (:func:`_changed_file`) was
  edited or deleted, or the record of these files is missing or unreadable;
- for integrate: another step found ``anzu.h5mu`` damaged where the plan does not look;
- ``--force`` (every step) or ``--from STEP`` (that step and every step after it) is given.

inspect and report take seconds and always run. A step whose modalities no sample has (for
example quantify when no sample has a protein image) is not needed: it is left out, its
report section says why, and the run continues (:data:`REQUIRES`).

Each step runs in its own process (``python -m anzu <step>``). The memory of a finished step
is then returned to the system before the next one starts, which matters for whole-slide
images, and each step's peak memory in run.json is its own. The run stops at the first step
with a failed check or an error; the step's own messages say why.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from anzu.config import Config
from anzu.outputs import (
    DAMAGED,
    fingerprint,
    input_identity,
    mark_not_run,
    read_run,
    write_json,
)

#: Analysis steps in run order (exports and the report are added after them).
ANALYSIS_STEPS: tuple[str, ...] = (
    "inspect", "qc-registration", "quantify", "qc", "structures", "agreement", "integrate",
    "proximity",
)  # fmt: skip

#: What each step needs: modalities that at least one sample must have together. Steps not
#: listed need only cells, which every sample has. Within a step, each sample takes part in
#: what its modalities allow.
REQUIRES: dict[str, tuple[str, ...]] = {
    # Only a protein image that is placed on a Xenium image can be misplaced: without
    # transcriptomics, the protein image is the reference itself.
    "qc-registration": ("rna", "protein"),
    "quantify": ("protein",),
    "agreement": ("rna", "protein"),
    "structures": ("structures",),
    "proximity": ("structures",),
}

#: How the modalities and annotation layers are named in messages.
MODALITY_NAMES: dict[str, str] = {"rna": "transcriptomics data", "protein": "a protein image",
                                  "structures": "structures"}  # fmt: skip


def unmet(config: Config, step: str) -> str | None:
    """Why a step does not apply to this configuration, or None when it does.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name.

    Returns
    -------
    str or None
        For example ``"no sample has a protein image"``; None when at least one sample has
        every modality the step needs (:data:`REQUIRES`).
    """
    needs = REQUIRES.get(step, ())
    if not needs or any(s.has(*needs) for s in config.samples):
        return None
    if len(needs) == 1:
        return f"no sample has {MODALITY_NAMES[needs[0]]}"
    return "no sample has both " + " and ".join(MODALITY_NAMES[m] for m in needs)


#: Steps that always run because they take seconds.
ALWAYS: frozenset[str] = frozenset({"inspect", "report"})

#: Steps whose outputs each step reads: when one of them reruns, the step reruns too.
UPSTREAM: dict[str, tuple[str, ...]] = {
    "qc": ("quantify",),
    "agreement": ("quantify", "qc"),
    "integrate": ("quantify", "qc"),
    "proximity": ("qc", "structures", "integrate"),
    # Both exports copy the cell table of anzu.h5mu, whose distance columns structures writes.
    "export-seurat": ("qc", "integrate", "structures"),
    "export-spatialdata": ("qc", "integrate", "structures"),
}

#: The main output of each step, relative to the output folder. A step whose output is
#: missing (deleted, or a copied run.json) reruns.
OUTPUT: dict[str, str] = {
    "qc-registration": "results/qc_registration.json",
    "quantify": "tables/protein_mean.parquet",
    "qc": "tables/cells_qc.parquet",
    "structures": "tables/structure_regions.csv",
    "agreement": "results/agreement.json",
    "integrate": "anzu.h5mu",
    "proximity": "results/proximity.json",
    # Not rna.h5ad or protein.h5ad: a run need not have both modalities.
    "export-seurat": "export/seurat/outlines.h5",
    "export-spatialdata": "anzu_spatialdata.zarr",
}


def steps_for(config: Config) -> list[str]:
    """All steps of a full run for this configuration, in order.

    Parameters
    ----------
    config
        The configuration (``export.formats`` decides which exports run).

    Returns
    -------
    list of str
        Step names.
    """
    exports = [f"export-{name}" for name in ("seurat", "spatialdata")
               if name in config.export.formats]  # fmt: skip
    return [*ANALYSIS_STEPS, *exports, "report"]


def command(step: str) -> list[str]:
    """Command-line arguments that run one step (without the configuration file).

    Parameters
    ----------
    step
        Step name.

    Returns
    -------
    list of str
        For example ``["quantify"]`` or ``["export", "--to", "seurat"]``.
    """
    if step.startswith("export-"):
        return ["export", "--to", step.removeprefix("export-")]
    return [step]


@dataclass
class Decision:
    """Whether a step runs, and why.

    Parameters
    ----------
    step
        Step name.
    run
        True when the step runs.
    reason
        Plain-language reason, shown in the console and the report.
    needed
        False when the step does not apply to this run (no sample has the modalities it
        needs, see :func:`unmet`).
    """

    step: str
    run: bool
    reason: str
    needed: bool = True


def _finished(record: dict) -> datetime:
    """Time at which a step last finished.

    Parameters
    ----------
    record
        The step's entry in run.json.

    Returns
    -------
    datetime
        The time, to the second (the earliest possible one when none is recorded).
    """
    finished = record.get("finished")
    return datetime.strptime(finished, "%d/%m/%Y %H:%M:%S") if finished else datetime.min


def _changed_file(config: Config, steps: list[str]) -> str | None:
    """Find a file of the structures step that later steps read and that is no longer its own.

    These are the masks and label images, which proximity reads, and the outlines
    (``structures/<name>.geojson``), which only the SpatialData export reads. No step reads
    the curation templates, the files for editing or the figures: users edit those as part
    of their work, so they do not count.

    The files are read in full, to compare their checksums. The masks are compressed, so
    this takes well under a second per sample, also for whole sections.

    Parameters
    ----------
    config
        The configuration.
    steps
        The steps of this run.

    Returns
    -------
    str or None
        What is wrong with the first such file, for the plan; None when all are as the step
        wrote them.
    """
    from anzu.structure_files import StructureFileError, current_file, output_names

    kinds = ["masks", "labels"]
    if "export-spatialdata" in steps:
        kinds.append("outlines")
    names = dict.fromkeys(output_names(entry.name, sample.id)[kind] for sample in config.samples
                          for entry in sample.structures for kind in kinds)  # fmt: skip
    for name in names:
        try:
            if current_file(config.output_dir, name) is None:
                return f"{name} is not in the record of its last run"
        except StructureFileError as err:
            return str(err)
    return None


def decide(config: Config, force: bool = False, from_step: str | None = None) -> list[Decision]:
    """Decide for every step whether it runs, before anything runs.

    A step that reruns because an earlier step reruns is decided here as well, so the plan
    printed at the start is the plan that is carried out (unless a step fails).

    Parameters
    ----------
    config
        The configuration.
    force
        Rerun every step.
    from_step
        Rerun this step and every step after it.

    Returns
    -------
    list of Decision
        One per step, in run order.

    Raises
    ------
    ValueError
        If ``from_step`` is not a step of this run.
    """
    # Imported here, because it loads the geometry libraries.
    from anzu.structure_distances import DamagedFileError, stored_distances

    steps = steps_for(config)
    if from_step is not None and from_step not in steps:
        raise ValueError(f"--from {from_step}: not a step of this run ({', '.join(steps)})")
    output_dir = Path(config.output_dir)
    recorded = (read_run(output_dir) or {}).get("steps", {})
    inputs = input_identity(config)  # once: it lists the input folders
    mudata_path = output_dir / OUTPUT["integrate"]
    damaged = False
    try:
        stored = stored_distances(mudata_path)
    except DamagedFileError:
        # For example the structures step was stopped while it replaced the distances in the
        # file: integrate makes it again.
        stored = []
        damaged = True
    rerun: set[str] = set()
    decisions = []
    for index, step in enumerate(steps):
        record = recorded.get(step)
        missing = unmet(config, step)
        if missing is not None:
            decisions.append(Decision(step, False, f"not needed: {missing}", needed=False))
            if record is not None or (step == "structures" and stored):
                # It ran before, and its outputs are now cleared (for example the distance
                # columns of anzu.h5mu when every structure was removed): the steps that
                # read them rerun. Distances without a record are from a first structures
                # run that stopped before it recorded itself; an export may have copied them.
                rerun.add(step)
            continue
        if step in ALWAYS:
            reason = "always runs (takes seconds)"
        elif force:
            reason = "--force"
        elif from_step is not None and index >= steps.index(from_step):
            reason = f"--from {from_step}"
        elif record is None:
            reason = "not run before"
        elif record.get("worst_finding") == "fail":
            reason = "a check failed last time"
        elif not (output_dir / OUTPUT[step]).exists():
            reason = f"its output {OUTPUT[step]} is missing"
        elif (step == "integrate" and damaged) or record.get("outdated_by") == DAMAGED:
            # The second: damage that a step met while it read the file (mark_damaged).
            reason = f"its output {OUTPUT[step]} is damaged or incomplete"
        elif record.get("fingerprint") != fingerprint(config, step, inputs):
            reason = "settings, inputs or anzu version changed"
        elif any(u in rerun for u in UPSTREAM.get(step, ())):
            reason = "a step it depends on reruns: " + ", ".join(
                u for u in UPSTREAM[step] if u in rerun
            )
        elif newer := [
            u
            for u in UPSTREAM.get(step, ())
            if u in recorded and _finished(recorded[u]) > _finished(record)
        ]:
            reason = "a step it depends on ran after it: " + ", ".join(newer)
        elif record.get("outdated_by") == step:
            # The step, or the removal of its results (mark_not_run), did not finish: both
            # replace or delete the record at the end.
            reason = "it was stopped while it changed its results"
        elif record.get("outdated_by"):
            # Set by mark_not_run, for example when every structure was removed and this
            # export did not rerun in the same run.
            reason = ("made before the results of a step it depends on were removed: "
                      + record["outdated_by"])  # fmt: skip
        elif step == "structures" and (changed := _changed_file(config, steps)):
            # Last, because it reads the files. The step keeps an edited file and writes its
            # own version under a new name, so the next run finds nothing changed.
            reason = changed
        else:
            decisions.append(Decision(step, False, "unchanged"))
            continue
        rerun.add(step)
        decisions.append(Decision(step, True, reason))
    return decisions


def run_pipeline(
    config: Config,
    config_path: Path,
    force: bool = False,
    from_step: str | None = None,
    echo: object = print,
) -> tuple[list[dict], str | None]:
    """Run every step that needs to run, each in its own process, and record the run.

    Parameters
    ----------
    config
        The configuration (already validated).
    config_path
        The configuration file, passed to each step's process.
    force
        Rerun every step.
    from_step
        Rerun this step and every step after it.
    echo
        Function that prints a line (the console).

    Returns
    -------
    tuple
        One record per step (step, action, reason, seconds) and the step that stopped the
        run (None if every step finished without a failed check).
    """
    # Here as well as in the steps that make them, which may not run any more.
    from anzu.structure_files import remove_left_folders

    for f in remove_left_folders(config.output_dir, "structures"):
        echo(f"  WARN  {f.check}: {f.message}")
    decisions = decide(config, force, from_step)
    echo("Plan:")
    for d in decisions:
        echo(f"  {'run ' if d.run else 'skip'}  {d.step:<20} {d.reason}")
    start = time.perf_counter()
    started = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    records: list[dict] = []
    stopped = None
    for d in decisions:
        if d.step == "report":
            continue  # built below, after the run is recorded, so it shows this run
        if not d.needed:
            # Written here, in this process (it takes milliseconds), so the report shows
            # why the step is missing instead of an earlier run's results.
            findings = mark_not_run(config, d.step, d.reason.removeprefix("not needed: "))
            # Its info finding repeats the reason in the plan; a warning is new.
            warned = [f for f in findings if f.level == "warn"]
            if warned:
                echo(f"\n=== {d.step} ===")
            for f in warned:
                echo(f"  WARN  {f.check}: {f.message}")
            records.append({"step": d.step, "action": "not needed", "reason": d.reason})
            continue
        if not d.run:
            records.append({"step": d.step, "action": "skipped", "reason": d.reason})
            continue
        echo(f"\n=== {d.step} ===")
        t0 = time.perf_counter()
        # The step prints its own findings; its exit code says whether a check failed (1),
        # the configuration was invalid (2) or it stopped with an error (anything else).
        code = subprocess.call([sys.executable, "-m", "anzu", *command(d.step), str(config_path)])
        record = {"step": d.step, "action": "ran", "reason": d.reason,
                  "seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
        if code != 0:
            record["action"] = "failed check" if code == 1 else f"stopped (exit code {code})"
            records.append(record)
            stopped = d.step
            break
        records.append(record)
    # Steps after a stop are listed as not run, so the record covers the whole plan.
    done = {r["step"] for r in records}
    records += [{"step": d.step, "action": "not run", "reason": f"the run stopped at {stopped}"}
                for d in decisions if d.step not in done and d.step != "report"]  # fmt: skip
    records.append({"step": "report", "action": "ran", "reason": "always runs (takes seconds)"})
    path = Path(config.output_dir) / "run.json"
    run = read_run(config.output_dir) or {"steps": {}}
    run["last_run"] = {
        "started": started,
        "seconds": round(time.perf_counter() - start, 1),
        "force": force,
        "from": from_step,
        "stopped_at": stopped,
        "steps": records,
    }
    write_json(path, run)

    from anzu.report.builder import build_report  # the report reads run.json, so it is last

    build_report(config.output_dir, config.project)
    return records, stopped
