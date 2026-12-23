"""Which files of the structures step are its own, and which to read.

The structures step writes files that users edit (the curation templates, the outlines for
editing, sometimes a mask), and users may keep files of their own next to them. So the step
records every file it writes, with a checksum of its content, in
``structures/written_files.json`` (:data:`RECORD_NAME`). A rerun deletes only files that are
in the record, still have that content and are not an input in the configuration. Every other
file stays as it is. When such a file has a name the step needs, the step writes its own
version next to it, with ``_new`` in the name.

The record also says which file holds the current version of each output, so the later steps
read that one and not a file the user edited (:func:`current_file`). Its paths are relative
to the output folder, so the folder can be moved.

A file is written to a temporary folder, recorded, and only then moved to its place. When a
run stops halfway, every file in place is therefore in the record, and an entry whose file
was never moved is harmless: another file at that path has another checksum.

A killed run cannot remove its temporary folders. The next run does
(:func:`remove_left_folders`).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from anzu.config import Config
from anzu.findings import Finding
from anzu.outputs import folder, input_identity

#: The record, relative to the output folder.
RECORD_NAME: str = "structures/written_files.json"

#: Layout version of the record. A record with another version is not read.
RECORD_VERSION: int = 1

#: The files the step writes, as patterns relative to the output folder. Only files that
#: match are ever deleted, and files of the user that match are listed in the findings.
PATTERNS: tuple[str, ...] = (
    "structures/*.geojson", "structures/masks/*.ome.tif", "structures/curation/*.csv",
    "structures/editing/*.geojson", "figures/structures_*.png", "figures/structures_*.svg",
)  # fmt: skip


#: What to do after a :class:`StructureFileError`, for the messages of later steps.
RUN_STRUCTURES: str = ("Run anzu structures first (or anzu run); it keeps files you changed or "
                       "added and writes its own version")  # fmt: skip


class StructureFileError(ValueError):
    """Raised when it is not clear which file holds the current version of an output."""


def output_names(name: str, sample_id: str) -> dict[str, str]:
    """Return the usual paths of the files for one structure name and sample.

    Parameters
    ----------
    name
        Structure name.
    sample_id
        Sample ID.

    Returns
    -------
    dict
        Paths relative to the output folder: ``masks``, ``labels``, ``curation``,
        ``editing`` and ``outlines`` (one file per structure name, for all samples).
    """
    return {
        "masks": f"structures/masks/{sample_id}_{name}.ome.tif",
        "labels": f"structures/masks/{sample_id}_{name}_labels.ome.tif",
        "curation": f"structures/curation/{sample_id}_{name}.csv",
        "editing": f"structures/editing/{sample_id}_{name}.geojson",
        "outlines": f"structures/{name}.geojson",
    }


def checksum(path: Path) -> str:
    """SHA-256 checksum of a file, read in chunks (masks of whole sections are large).

    Parameters
    ----------
    path
        The file.

    Returns
    -------
    str
        The checksum as hexadecimal digits.
    """
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_record(output_dir: Path) -> dict[str, dict[str, str]] | None:
    """Read the record of the files the structures step wrote.

    Parameters
    ----------
    output_dir
        The run's output folder.

    Returns
    -------
    dict or None
        ``files`` (path to checksum) and ``current`` (usual path of an output to the path
        that holds its current version), relative to the output folder. None when there is
        no record.

    Raises
    ------
    StructureFileError
        When there is a record but it cannot be understood. This is not the same as having
        no record: which files are the step's own is then unknown.
    """
    path = Path(output_dir) / RECORD_NAME
    if not os.path.lexists(path):
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != RECORD_VERSION:
            raise ValueError(f"layout version {data['version']!r}")
        files, current = dict(data["files"]), dict(data["current"])
        # The record decides what is deleted, so a damaged or edited one must not be able to
        # name files other than the step's outputs.
        for name in [*files, *current, *current.values()]:
            if not any(_matches(name, pattern) for pattern in PATTERNS):
                raise ValueError(f"unexpected path {name!r}")
        if not all(re.fullmatch("[0-9a-f]{64}", str(value)) for value in files.values()):
            raise ValueError("a checksum is not valid")
        if not set(current.values()) <= set(files):
            raise ValueError("a current file has no checksum")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
        raise StructureFileError(f"the record {RECORD_NAME} cannot be read ({err})") from err
    return {"files": files, "current": current}


def _matches(name: str, pattern: str) -> bool:
    """Whether a relative path matches a pattern, with ``*`` matching within one folder.

    Parameters
    ----------
    name
        Path relative to the output folder, with forward slashes.
    pattern
        One of :data:`PATTERNS`.

    Returns
    -------
    bool
        True when it matches.
    """
    return re.fullmatch(re.escape(pattern).replace(r"\*", r"[^/\\]+"), name) is not None


def current_file(output_dir: Path, name: str) -> Path | None:
    """Find the file that holds the structures step's current version of an output.

    Parameters
    ----------
    output_dir
        The run's output folder.
    name
        The output's usual path, relative to the output folder (see :func:`output_names`).

    Returns
    -------
    Path or None
        The file to read, or None when the last run of the step did not write this output.

    Raises
    ------
    StructureFileError
        When the file is missing, cannot be opened or changed after the step wrote it, so
        that anzu's version no longer exists, or when the record is missing or cannot be
        read. The step always writes a record, so without one a file with the usual name may
        be the user's.
    """
    record = read_record(output_dir)
    if record is None:
        raise StructureFileError(f"there is no record of the structures step ({RECORD_NAME})")
    if name not in record["current"]:
        return None
    actual = record["current"][name]
    path = Path(output_dir) / actual
    if not path.is_file():
        raise StructureFileError(f"{actual} is missing, although the structures step wrote it")
    try:
        digest = checksum(path)
    except OSError as err:  # for example without read permission
        raise StructureFileError(f"{actual} cannot be read ({err.strerror})") from err
    if digest != record["files"][actual]:
        raise StructureFileError(f"{actual} changed after the structures step wrote it")
    return path


#: Start of the names of anzu's temporary folders. Only folders with such a name are removed.
TEMPORARY_PREFIX: str = ".anzu_tmp_"

#: File in each temporary folder that stays locked while its process runs.
LOCK_NAME: str = ".lock"


@contextmanager
def temporary_folder(parent: Path) -> Iterator[Path]:
    """Make a temporary folder that a later run can recognize when this one is killed.

    Parameters
    ----------
    parent
        An existing folder of the output folder: large files stay on its drive, and finished
        ones can be moved from there to their place.

    Yields
    ------
    Path
        The folder. It is removed after the block, also after an error.
    """
    with tempfile.TemporaryDirectory(dir=parent, prefix=TEMPORARY_PREFIX) as work:
        path = Path(work) / f"{LOCK_NAME}_new"
        # The system releases the lock when the process ends, however it ends.
        with path.open("w") as lock:
            # Named .lock only once it is locked: remove_left_folders, in another process,
            # leaves a folder without that file alone. It stays so on file systems without
            # locks (some network drives), where nobody can tell whether it is in use.
            with suppress(OSError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path.rename(path.with_name(LOCK_NAME))
            yield Path(work)


def remove_left_folders(output_dir: Path, check: str) -> list[Finding]:
    """Remove the temporary folders of runs that were killed; they may hold large masks.

    A folder that another running anzu process uses is locked and stays.

    Parameters
    ----------
    output_dir
        The run's output folder.
    check
        Check name for the finding, for example ``"structures"``.

    Returns
    -------
    list of Finding
        A warning that names the folders that could not be removed, if any.
    """
    left = []
    for parent in sorted({Path(pattern).parent for pattern in PATTERNS}):
        for path in sorted((Path(output_dir) / parent).glob(f"{TEMPORARY_PREFIX}*")):
            if path.is_symlink() or not path.is_dir():
                continue  # anzu makes only folders
            try:
                # Closed before the folder is removed: a network drive keeps an open file.
                with (path / LOCK_NAME).open("r+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(path)
            except BlockingIOError:
                continue  # its process is running
            except OSError as err:
                if not path.exists():
                    continue  # its own process just removed it
                unknown = isinstance(err, FileNotFoundError)
                why = "no lock file, so it may be in use" if unknown else err.strerror
                left.append(f"{parent.as_posix()}/{path.name} ({why})")
    if not left:
        return []
    return [Finding("warn", check, "temporary folders of an earlier run could not be removed: "
                    f"{', '.join(left)}. Delete them when no other anzu run uses this output "
                    "folder")]  # fmt: skip


def _new_name(name: str, number: int) -> str:
    """Put ``_new`` (and a number from the second on) before the ending of a file name.

    Parameters
    ----------
    name
        Path, for example ``"structures/masks/A_plaques.ome.tif"``.
    number
        1 for ``_new``, 2 for ``_new2``, and so on.

    Returns
    -------
    str
        For example ``"structures/masks/A_plaques_new.ome.tif"``. Sample IDs may contain
        dots, so only the known double ending ``.ome.tif`` is treated as one.
    """
    ending = ".ome.tif" if name.endswith(".ome.tif") else Path(name).suffix
    return f"{name.removesuffix(ending)}_new{number if number > 1 else ''}{ending}"


def _state(path: Path) -> tuple[int, ...] | None:
    """Describe a file, to see later whether it was replaced or changed without reading it.

    Parameters
    ----------
    path
        The file.

    Returns
    -------
    tuple or None
        Device, inode, size and times of the last change. None when there is no regular file:
        the step never writes links, so a link was made by the user.
    """
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _spelled_so(path: Path) -> bool:
    """Whether a file has exactly this name on disk.

    Parameters
    ----------
    path
        Path of an existing file.

    Returns
    -------
    bool
        False when the file system ignores case (as on macOS) and the file is spelled
        differently: ``A_Plaques`` is then found as ``A_plaques``, but is another name.
    """
    return path.name in os.listdir(path.parent)


def _move_to_free(source: Path, target: Path) -> bool:
    """Move a file to a name that is free, without replacing a file saved there meanwhile.

    Parameters
    ----------
    source
        The file, in a temporary folder on the same volume.
    target
        Its place.

    Returns
    -------
    bool
        False when there is a file at the target after all; nothing is moved then.
    """
    try:
        # A hard link fails when the target exists, unlike a move. The other name of the
        # file goes with its temporary folder.
        os.link(source, target)
    except FileExistsError:
        return False
    except OSError:
        # Some file systems have no hard links (exFAT, some network drives). There is no
        # full guarantee there: a file saved between the check and the move is overwritten.
        # Other problems, such as a folder without write access, stop the move too.
        if os.path.lexists(target):
            return False
        os.replace(source, target)
    return True


class StructureFiles:
    """The output files of one run of the structures step.

    Creating it changes nothing on disk. Call :meth:`start` before the first file is
    written, write files through :meth:`writing` and :meth:`drawing`, and call
    :meth:`finish` at the end.

    Parameters
    ----------
    config
        The configuration. Its input files are never deleted, replaced or moved.
    """

    def __init__(self, config: Config) -> None:
        """Find the configured inputs and the names of the step's outputs."""
        self.output_dir = Path(config.output_dir)
        #: Checksum by path, and the current version's path by usual path (see read_record).
        self.files: dict[str, str] = {}
        self.current: dict[str, str] = {}
        #: Files written in this run.
        self.written: set[str] = set()
        #: Files of the last run that could not be opened, so may have been changed.
        self.unreadable: set[str] = set()
        #: Figure names (without ending) that had to be changed, by usual name.
        self.figure_names: dict[str, str] = {}
        #: Whether the folder had a record: "read", "missing" or "unreadable".
        self.state = "read"
        self._findings: list[Finding] = []
        self._usual = {n for sample in config.samples for entry in sample.structures
                       for n in output_names(entry.name, sample.id).values()}  # fmt: skip
        inputs = [Path(p) for p in input_identity(config)]
        # Compared without symbolic links, and by the file itself: on a file system that
        # ignores case, or with hard links, two different paths can be one file.
        self._input_paths = {p.resolve() for p in inputs}
        self._input_ids = {(s.st_dev, s.st_ino) for s in (p.stat() for p in inputs if p.exists())}

    def _is_input(self, name: str) -> bool:
        """Whether a path is an input file of the configuration.

        Parameters
        ----------
        name
            Path relative to the output folder.

        Returns
        -------
        bool
            True also when the configured file does not exist: a file written there would be
            taken for the user's own on the next run.
        """
        path = self.output_dir / name
        if path.resolve() in self._input_paths:
            return True
        if not path.exists():
            return False
        info = path.stat()
        return (info.st_dev, info.st_ino) in self._input_ids

    def _save(self) -> None:
        """Write the record, replacing the old one in one move so it is never half written."""
        path = folder(self.output_dir, "structures") / Path(RECORD_NAME).name
        partial = path.with_name(f".{path.name}.partial")
        data = {"version": RECORD_VERSION, "files": self.files, "current": self.current}
        partial.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(partial, path)

    def start(self) -> None:
        """Delete the files of the previous run that are still the step's own.

        So names, samples or figures that are no longer in the configuration leave nothing
        behind. Without a readable record nothing is deleted.
        """
        try:
            record = read_record(self.output_dir)
        except StructureFileError as err:
            self.state = "unreadable"
            # Keep the damaged record for the user to look at. It is copied, not moved, so a
            # run that stops in between does not leave a folder without a record.
            path = self.output_dir / RECORD_NAME
            number = 1
            while os.path.lexists(copy := path.with_name(f"written_files_unreadable{number}.json")):
                number += 1
            try:
                shutil.copyfile(path, copy)
            except OSError:  # it cannot be opened, but it can still be moved
                os.replace(path, copy)
            self._findings.append(
                Finding("warn", "structures", f"{err}, so anzu does not know which files in "
                        "the output folder are its own and replaces none of them. The old "
                        f"record is kept as structures/{copy.name}")
            )  # fmt: skip
            self._save()
            return
        if record is None:
            # The record is first saved with the first file: a run that stops before that
            # leaves the folder as it was.
            self.state = "missing"
            return
        for name, recorded in record["files"].items():
            path = self.output_dir / name
            if not os.path.lexists(path):
                continue
            if not self._is_input(name) and self._unchanged(name, recorded):
                path.unlink()
            else:
                self.files[name] = recorded
        self._save()

    def _unchanged(self, name: str, recorded: str) -> bool:
        """Check that a file still has the recorded content.

        Parameters
        ----------
        name
            Path relative to the output folder.
        recorded
            Its checksum in the record.

        Returns
        -------
        bool
            False when it is missing, a link, has another content, or cannot be opened (then
            nothing says whether it changed; :meth:`finish` names it).
        """
        path = self.output_dir / name
        # The state is taken first: a file saved while a large mask is read differs from it.
        state = _state(path)
        if state is None:
            return False
        try:
            digest = checksum(path)
        except PermissionError:
            self.unreadable.add(name)
            return False
        return digest == recorded and _state(path) == state

    def _available(self, name: str, usual: str) -> bool:
        """Whether a path is free for a file of the step.

        The files of the previous run are already deleted (:meth:`start`), so any file that
        exists is not the step's to replace, or was written in this run.

        Parameters
        ----------
        name
            Path to check, relative to the output folder.
        usual
            The output's usual path. ``name`` is this path or a ``_new`` version of it.

        Returns
        -------
        bool
            True when nothing is there and the path is not a configured input.
        """
        if self._is_input(name) or os.path.lexists(self.output_dir / name):
            return False
        # Not the usual name of another output (a structure may be called plaques_new).
        return name == usual or name not in self._usual

    def _claim(self, name: str, digest: str) -> None:
        """Record a finished file, before it is moved to its place.

        Parameters
        ----------
        name
            Its place, relative to the output folder.
        digest
            Its checksum.
        """
        self.files[name] = digest
        self._save()

    def _place(self, temporary: Path, usual: str, digest: str) -> bool:
        """Record a finished file and move it to its usual path or a ``_new`` version of it.

        Parameters
        ----------
        temporary
            The finished file, on the same volume as its place.
        usual
            The output's usual path, relative to the output folder.
        digest
            The file's checksum.

        Returns
        -------
        bool
            False when the user saved a file there in the meantime: nothing was moved then,
            and another name is needed.
        """
        name, number = usual, 0
        while not self._available(name, usual):
            number += 1
            name = _new_name(usual, number)
        self.current[usual] = name
        self._claim(name, digest)
        moved = _move_to_free(temporary, self.output_dir / name)
        if moved:
            self.written.add(name)
        else:
            del self.files[name]
        return moved

    @contextmanager
    def writing(self, usual: str) -> Iterator[Path]:
        """Write one output file: ``with files.writing(name) as path: write(path)``.

        Parameters
        ----------
        usual
            The output's usual path, relative to the output folder (see
            :func:`output_names`).

        Yields
        ------
        Path
            A temporary file name to write to. After the block, the file is recorded and
            moved to its usual path, or to a ``_new`` version of it when another file that
            is not the step's own is there. After an error, nothing is kept.
        """
        place = folder(self.output_dir, str(Path(usual).parent))
        with temporary_folder(place) as work:
            temporary = work / Path(usual).name
            yield temporary
            # Before the name is chosen: this takes seconds for a large mask.
            digest = checksum(temporary)
            while not self._place(temporary, usual, digest):
                pass

    @contextmanager
    def drawing(self) -> Iterator[Path]:
        """Draw figures: ``with files.drawing() as fig_dir: plot(..., fig_dir)``.

        Yields
        ------
        Path
            A temporary folder for the figures (PNG and SVG). After the block, they are
            recorded and moved to ``figures/``. Figures are redrawn in place, also over a
            file that is not the step's own. Only a configured input, or a file whose name
            differs in case, is never replaced: the figure then gets a ``_new`` name, see
            :attr:`figure_names`.

        Raises
        ------
        FileExistsError
            When the user saves a file under that ``_new`` name at the same moment.
        """
        fig_dir = folder(self.output_dir, "figures")
        with temporary_folder(fig_dir) as work:
            yield work
            # Without hidden files: the lock, and on exFAT drives a "._" file that macOS adds
            # to each figure.
            drawn = sorted(p for p in work.iterdir() if not p.name.startswith("."))
            for usual in dict.fromkeys(p.stem for p in drawn):
                endings = [p.suffix for p in drawn if p.stem == usual]
                # The PNG and SVG of a figure keep the same name.
                stem, number = usual, 0
                while any(self._is_input(f"figures/{stem}{e}")
                          or (os.path.lexists(fig_dir / f"{stem}{e}")
                              and (number or not _spelled_so(fig_dir / f"{stem}{e}")))
                          for e in endings):  # fmt: skip
                    number += 1
                    stem = f"{usual}_new{number if number > 1 else ''}"
                if stem != usual:
                    self.figure_names[usual] = stem
                for ending in endings:
                    temporary, name = work / f"{usual}{ending}", f"figures/{stem}{ending}"
                    self._claim(name, checksum(temporary))
                    if stem == usual:
                        os.replace(temporary, self.output_dir / name)
                    elif not _move_to_free(temporary, self.output_dir / name):
                        raise FileExistsError(f"{name} was saved by another program")
                    self.written.add(name)

    def finish(self) -> list[Finding]:
        """Save the record and say which files of the user were kept.

        Returns
        -------
        list of Finding
            The files that were kept and the ``_new`` files that were written; warnings when
            the folder had no (readable) record, or when a file that is not a configured
            input has the usual name of an output.
        """
        # Saved also when nothing was written, so the later steps do not take files that were
        # kept for results of this run.
        self._save()
        found = self._findings
        kept = sorted({p.relative_to(self.output_dir).as_posix()
                       for pattern in PATTERNS for p in self.output_dir.glob(pattern)
                       if not p.name.startswith(".")} - self.written)  # fmt: skip
        if kept:
            listed = ", ".join(n + (" (configured input)" if self._is_input(n) else
                                    " (cannot be read)" if n in self.unreadable else "")
                               for n in kept)  # fmt: skip
            if self.state == "missing":
                message = (
                    f"the output folder had no record of the files anzu wrote ({RECORD_NAME}). "
                    f"Kept, since they may be yours: {listed}. Delete those you do not need"
                )
            else:
                message = f"kept files that are not anzu's own or were changed: {listed}"
            level = "info" if self.state == "read" else "warn"
            found.append(Finding(level, "structures", message))
        renamed = {usual: name for usual, name in self.current.items() if usual != name}
        renamed |= {f"figures/{usual}.*": f"figures/{name}.*"
                    for usual, name in self.figure_names.items()}  # fmt: skip
        if renamed:
            # A kept mask or outline file under the usual name is easily taken for anzu's
            # current one. A configured input is there on purpose.
            surprising = any(not self._is_input(u) for u in self.current if u in renamed)
            found.append(
                Finding("warn" if surprising else "info", "structures",
                        "wrote anzu's version under a new name, because another file has the "
                        "usual one: " + ", ".join(sorted(renamed.values()))
                        + ". Later steps read these files")
            )  # fmt: skip
        return found
