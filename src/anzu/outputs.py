"""Output folder layout and the run record.

output_dir/
  report.html             the report, rebuilt after every step
  run.json                versions, settings used, and one record per step
  results/<step>.json     summaries and findings of each step (the report reads these)
  tables/                 per-cell and per-check tables (Parquet and CSV)
  figures/                every report figure as PNG and SVG
  cells/                  cell outlines read from files (samples without transcriptomics)
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import resource
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from anzu import __version__
from anzu.config import CellsConfig, Config
from anzu.findings import Finding

#: Packages whose versions are recorded in run.json.
RECORDED_PACKAGES: tuple[str, ...] = (
    "spatialdata", "spatialdata-io", "anndata", "scanpy", "numpy", "pandas", "shapely",
    "tifffile", "zarr", "dask",
)  # fmt: skip


#: Configuration sections each step reads, including those of the steps whose outputs it
#: uses (so a changed quantification setting also marks qc, agreement and integrate as out
#: of date). Dotted names select a subsection. Used for the fingerprints in run.json.
#: ``figures`` is left out on purpose: it changes how figures look, not any result, so
#: turning the scale bar on or off does not rerun a step (``anzu run --from`` redraws them).
STEP_SECTIONS: dict[str, tuple[str, ...]] = {
    "inspect": ("samples", "channels"),
    "qc-registration": ("samples", "channels", "qc.registration"),
    "quantify": ("samples", "channels", "quantify"),
    "qc": ("samples", "channels", "quantify", "qc.ids", "qc.channels", "structures.tissue",
           "rna.filters", "protein"),
    "agreement": ("samples", "channels", "quantify", "qc.ids", "qc.channels",
                  "structures.tissue", "rna", "protein", "marker_pairs", "agreement"),
    "integrate": ("samples", "channels", "quantify", "qc.ids", "qc.channels",
                  "structures.tissue", "rna", "protein", "integration"),
    "export-seurat": ("samples", "channels", "quantify", "qc.ids", "qc.channels",
                      "structures.tissue", "rna", "protein", "integration", "export.rscript"),
    "export-spatialdata": ("samples", "channels", "quantify", "qc.ids", "qc.channels",
                           "structures.tissue", "rna", "protein", "integration",
                           "export.images", "export.image_um"),
    "structures": ("samples", "channels", "qc.registration", "structures"),
    "proximity": ("samples", "channels", "quantify", "qc.ids", "qc.channels", "rna",
                  "protein", "integration", "qc.registration", "structures", "proximity"),
}  # fmt: skip

#: Steps that read the structure entries of the samples. For every other
#: step the entries, and the files only they use, are left out of the fingerprint, so adding
#: or changing a structure does not rerun quantify or integrate.
STRUCTURE_STEPS: frozenset[str] = frozenset({"structures", "proximity"})


def folder(output_dir: Path, name: str) -> Path:
    """Return a subfolder of the output folder, creating it if needed.

    Parameters
    ----------
    output_dir
        The run's output folder.
    name
        Subfolder name, for example ``"tables"``.

    Returns
    -------
    Path
        The subfolder.
    """
    path = Path(output_dir) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def replacing(path: Path) -> Iterator[Path]:
    """Replace a file only once its new version is complete.

    Gives a temporary name (``.partial``) to write to and moves that file into place at the
    end, so a stop or an error while writing leaves the old file as it was. An error also
    removes the partial file; one left by a killed run is overwritten by the next. Both
    files take disk space until the new one is complete.

    Moving a file ignores what writing into the old one respects, so this is done here: a
    link stays a link (the file it points to is replaced), a write-protected file is not
    replaced, and the new file gets the permissions of the old one.

    Parameters
    ----------
    path
        The file to write or replace.

    Yields
    ------
    Path
        Where to write the new version, in the folder of the real file.

    Raises
    ------
    PermissionError
        When the file exists and is write-protected; nothing is written.
    """
    path = Path(path).resolve()
    exists = path.exists()
    if exists and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, "the file is write-protected", str(path))
    partial = path.with_name(f"{path.name}.partial")
    try:
        yield partial
        if exists:
            shutil.copymode(path, partial)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)  # only there after an error or Ctrl-C


def write_json(path: Path, data: object) -> None:
    """Write data as indented JSON (UTF-8), creating parent folders.

    An existing file is replaced only once the new one is complete (:func:`replacing`).

    Parameters
    ----------
    path
        Output file.
    data
        JSON-serializable data; paths and numpy numbers are converted to strings or floats.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(path) as partial:
        partial.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: object) -> object:
    """Convert values that the json module cannot handle.

    Parameters
    ----------
    value
        A path, numpy scalar or other object.

    Returns
    -------
    object
        A JSON-compatible value.
    """
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    if hasattr(value, "tolist"):  # numpy arrays
        return value.tolist()
    return str(value)


def read_json(path: Path) -> dict | None:
    """Read a JSON file, or return None if it does not exist.

    Parameters
    ----------
    path
        JSON file.

    Returns
    -------
    dict or None
        The parsed content.
    """
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def read_run(output_dir: Path) -> dict | None:
    """Read ``run.json``, or return None if it does not exist.

    Parameters
    ----------
    output_dir
        The run's output folder.

    Returns
    -------
    dict or None
        The run record.

    Raises
    ------
    ValueError
        When the file is not valid JSON, for example because it was cut off. It is not
        treated as missing: that would rerun every step without saying why.
    """
    path = Path(output_dir) / "run.json"
    try:
        return read_json(path)
    except ValueError as err:
        raise ValueError(f"{path} cannot be read ({err}). It records which steps are up to "
                         "date. Delete it to continue; every step runs again in the next anzu "
                         "run") from err  # fmt: skip


def package_versions() -> dict[str, str]:
    """Versions of anzu, Python and the main dependencies.

    Returns
    -------
    dict
        Package name to version string.
    """
    versions = {"anzu": __version__, "python": platform.python_version()}
    for name in RECORDED_PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def peak_memory_gb() -> dict[str, float]:
    """Peak memory (resident set size) of this process and of its finished worker processes.

    Returns
    -------
    dict
        ``main_gb`` (this process) and ``largest_worker_gb`` (the largest single worker
        process that has finished), in gigabytes. Workers run at the same time, so the
        machine's total peak can be up to the main process plus all workers together.
    """
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    unit = 1 if sys.platform == "darwin" else 1024
    main = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
    workers = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * unit
    return {"main_gb": round(main / 1e9, 2), "largest_worker_gb": round(workers / 1e9, 2)}


def file_identity(path: Path) -> list:
    """Name, size and modification time of a file, or of the files in a folder.

    Files are identified by size and modification time, not by their content: hashing
    whole-slide images would take minutes per run. For a folder (a Xenium output), the files
    directly in it and in its direct subfolders count; Xenium writes its outputs once, so
    this catches a replaced or re-exported folder.

    Parameters
    ----------
    path
        A file or folder.

    Returns
    -------
    list
        ``[name, size, mtime_ns]`` entries, sorted; ``[["missing"]]`` if the path does not
        exist (for example, a drive that is not connected).
    """
    path = Path(path)
    if not path.exists():
        return [["missing"]]
    if path.is_file():
        st = path.stat()
        return [[path.name, st.st_size, st.st_mtime_ns]]
    entries = []
    for top in os.scandir(path):
        if top.is_file():
            st = top.stat()
            entries.append([top.name, st.st_size, st.st_mtime_ns])
        elif top.is_dir():
            for inner in os.scandir(top.path):
                if inner.is_file():
                    st = inner.stat()
                    entries.append([f"{top.name}/{inner.name}", st.st_size, st.st_mtime_ns])
    return sorted(entries)


def input_identity(config: Config) -> dict[str, list]:
    """Identity of every input file of every sample (see :func:`file_identity`).

    Parameters
    ----------
    config
        The configuration.

    Returns
    -------
    dict
        Input path to its identity.
    """
    paths = []
    for sample in config.samples:
        paths += sample_paths(sample) + structure_paths(sample)
    return {str(p): file_identity(p) for p in paths}


def sample_paths(sample: object) -> list[Path]:
    """Input files and folders of a sample outside its structure entries.

    Parameters
    ----------
    sample
        A sample's configuration (``SampleConfig``).

    Returns
    -------
    list of Path
        The paths that are set: the transcriptomics folder, the files of the protein image
        and of the cell outlines, and the labels.
    """
    paths = []
    if sample.transcriptomics is not None:
        paths.append(sample.transcriptomics.path)
    if sample.protein is not None:
        paths += [sample.protein.image, sample.protein.transform,
                  sample.protein.channel_names, sample.protein.background_regions]  # fmt: skip
    if isinstance(sample.cells, CellsConfig):
        paths += sample.cells.paths
    paths.append(sample.labels)
    return [p for p in paths if p is not None]


def structure_paths(sample: object) -> list[Path]:
    """Files of a sample's structure entries (images, transforms, outlines).

    Parameters
    ----------
    sample
        A sample's configuration (``SampleConfig``).

    Returns
    -------
    list of Path
        The files that are set.
    """
    paths = []
    for entry in sample.structures:
        paths += [
            entry.image,
            entry.transform,
            entry.channel_names,
            entry.polygons,
            entry.mask,
            entry.stained_region,
            entry.curation,
        ]
    return [p for p in paths if p is not None]


def _section(dump: dict, dotted: str) -> object:
    """One section of the configuration dump, by dotted name (``"qc.registration"``).

    Parameters
    ----------
    dump
        ``Config.model_dump(mode="json")``.
    dotted
        Section name.

    Returns
    -------
    object
        The section's values.
    """
    value = dump
    for part in dotted.split("."):
        value = value[part]
    return value


def fingerprint(config: Config, step: str, inputs: dict[str, list] | None = None) -> str:
    """Fingerprint of everything a step's result depends on.

    Combines the anzu version, the configuration sections the step reads (and those of the
    steps before it, :data:`STEP_SECTIONS`) and the identity of the input files. ``anzu
    run`` reruns a step when its fingerprint differs from the one recorded in run.json.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name, a key of :data:`STEP_SECTIONS`.
    inputs
        Input identity from :func:`input_identity`, if already computed.

    Returns
    -------
    str
        A 16-character hexadecimal fingerprint.
    """
    dump = config.model_dump(mode="json")
    inputs = inputs if inputs is not None else input_identity(config)
    if step != "proximity":
        # Only the proximity step compares donors; setting a donor reruns nothing else.
        for s in dump["samples"]:
            s.pop("donor", None)
    if step not in STRUCTURE_STEPS:
        # Steps that do not read structures ignore their entries, and the files that only
        # those entries name. A file that any sample also uses for something else (for
        # example one transform for the protein image and a structure image) still counts.
        dump["samples"] = [{k: v for k, v in s.items() if k != "structures"}
                           for s in dump["samples"]]  # fmt: skip
        used = {str(p) for s in config.samples for p in sample_paths(s)}
        inputs = {k: v for k, v in inputs.items() if k in used}
    content = {
        "anzu": __version__,
        "settings": {name: _section(dump, name) for name in STEP_SECTIONS[step]},
        "inputs": inputs,
    }
    text = json.dumps(content, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def record_step(
    config: Config, step: str, seconds: float, worst: str, extra: dict | None = None
) -> None:
    """Add or replace one step's record in ``run.json``.

    Parameters
    ----------
    config
        The configuration used (stored in full, with defaults filled in).
    step
        Step name, for example ``"inspect"``.
    seconds
        Wall-clock time the step took.
    worst
        Most severe finding level of the step.
    extra
        More values to store with the step, for example peak memory.
    """
    path = Path(config.output_dir) / "run.json"
    run = read_run(config.output_dir) or {"steps": {}}
    run["versions"] = package_versions()
    run["config"] = config.model_dump(mode="json")
    run["steps"][step] = {
        "finished": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "seconds": round(seconds, 2),
        "worst_finding": worst,
        # What the result depends on; anzu run compares it to decide whether to rerun.
        "fingerprint": fingerprint(config, step) if step in STEP_SECTIONS else None,
        # Peak of this process so far: the step's own peak when it runs on its own (each
        # command, and each step of anzu run, is a separate process).
        "peak_memory": peak_memory_gb(),
        **(extra or {}),
    }
    write_json(path, run)


#: The results files (``results/<stem>.json``) each step writes, for the steps that can be
#: left out of a run because no sample has the modalities they need.
RESULT_FILES: dict[str, tuple[str, ...]] = {
    "qc-registration": ("qc_registration",),
    "quantify": ("quantify",),
    "agreement": ("agreement",),
    "structures": ("structures",),
    "proximity": ("proximity",),
}


#: Value of ``outdated_by`` in the record of a step whose main output was found damaged.
DAMAGED: str = "damaged output"


def mark_unfinished(config: Config, step: str) -> None:
    """Mark a step's record in ``run.json`` as out of date before the step changes its results.

    If the step then stops halfway and the user restores the earlier settings or input
    files, the record fits them again, but the results do not. ``anzu run`` reruns a marked
    step. :func:`record_step` replaces the record, and so the mark, when the step finishes.

    Every step that can be skipped calls this right before its first change of an output,
    not when it starts: a stop before that changes nothing, so nothing has to rerun.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name. Nothing is written when it has no record: it then runs in any case.
    """
    _mark(config, step, step)


def has_finished(output_dir: Path, step: str) -> bool:
    """Whether the results of a step in the output folder are those of a finished run.

    Parameters
    ----------
    output_dir
        The run's output folder.
    step
        Step name.

    Returns
    -------
    bool
        False when the step never ran, or was stopped (or is still running) after it began
        to change its results (:func:`mark_unfinished`).
    """
    record = (read_run(output_dir) or {}).get("steps", {}).get(step)
    return record is not None and record.get("outdated_by") != step


def mark_damaged(config: Config, step: str) -> None:
    """Mark a step's record in ``run.json`` because its main output was found damaged.

    For damage that a step meets while it reads the file, but that the plan of ``anzu run``
    does not see (it reads only the column names of ``anzu.h5mu``). The next ``anzu run``
    then makes the file again, and :func:`record_step` removes the mark.

    Parameters
    ----------
    config
        The configuration.
    step
        The step that writes the file. Nothing is written when it has no record.
    """
    _mark(config, step, DAMAGED)


def _mark(config: Config, step: str, by: str) -> None:
    """Set ``outdated_by`` in a step's record in ``run.json``, if it has a record.

    An earlier mark is replaced: every mark makes the step rerun, and the newest one gives
    the reason that fits best.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name.
    by
        What made the record out of date: a step name, or :data:`DAMAGED`.
    """
    path = Path(config.output_dir) / "run.json"
    run = read_run(config.output_dir)
    if run is not None and step in run.get("steps", {}):
        run["steps"][step]["outdated_by"] = by
        write_json(path, run)


def mark_not_run(config: Config, step: str, reason: str) -> list[Finding]:
    """Record that a step does not apply to this run, so the report says so.

    Writes the step's results files with only the reason (replacing results of an earlier
    run with other inputs, which would otherwise still be shown) and removes the step's
    record from ``run.json``. For the structures step it also removes the distance columns
    from ``anzu.h5mu``, and first marks the steps that read them, and the structures step
    itself, as out of date (``outdated_by`` in their records). When ``anzu.h5mu`` is
    damaged, integrate is marked, so that it makes the file again.

    Parameters
    ----------
    config
        The configuration.
    step
        Step name, for example ``"quantify"``.
    reason
        Why the step does not apply, for example ``"no sample has a protein image"``.

    Returns
    -------
    list of Finding
        An info finding with the reason, and a warning when ``anzu.h5mu`` is damaged.
    """
    findings = [Finding("info", step, f"not run: {reason}")]
    # Until the record is removed below, it must not say that these results are up to date.
    mark_unfinished(config, step)
    for stem in RESULT_FILES.get(step, ()):
        write_json(folder(config.output_dir, "results") / f"{stem}.json",
                   {"not_run": reason, "findings": [f.to_dict() for f in findings],
                    "figures": []})  # fmt: skip
    path = Path(config.output_dir) / "run.json"
    run = read_run(config.output_dir)
    recorded = run is not None and step in run.get("steps", {})
    if step == "structures":
        # No sample has structures any more: remove the distance columns that an earlier
        # structures run wrote into anzu.h5mu. Imported here, so steps
        # without structures do not load the geometry libraries.
        from anzu.pipeline import UPSTREAM  # here, because pipeline imports this module
        from anzu.structure_distances import DamagedFileError, stored_distances, update_mudata

        mudata_path = Path(config.output_dir) / "anzu.h5mu"
        # Distances without a record: the first run of the structures step stopped before it
        # recorded itself.
        try:
            distances = bool(stored_distances(mudata_path))
        except DamagedFileError:
            distances = True  # it cannot be told
        if run is not None and (recorded or distances):
            # The exports may still hold those distances. Their mark stays until they run
            # again, because record_step replaces the whole record. The structures record is
            # marked too, and all of it is written before the columns are removed: if this
            # stops in between and the structures are configured again, that record would
            # otherwise say that the step is up to date, without its distances in anzu.h5mu.
            for other, record in run["steps"].items():
                if other == step or step in UPSTREAM.get(other, ()):
                    record["outdated_by"] = step
            write_json(path, run)
        try:
            update_mudata(mudata_path, None)
        except DamagedFileError as err:
            # Nothing to remove: integrate writes the file again. The plan of anzu run may
            # not see the damage (inside a column), so integrate is marked for the next run.
            mark_damaged(config, "integrate")
            run = read_run(config.output_dir)  # with the mark
            findings.append(Finding("warn", step, f"{err}; anzu integrate makes it again (anzu "
                                    "run does this, at the latest the next time)"))  # fmt: skip
    if recorded:
        del run["steps"][step]
        write_json(path, run)
    return findings
