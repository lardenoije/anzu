"""The record of the structures step's files: what may be deleted, replaced and read."""

import errno
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from anzu.config import Config
from anzu.structure_files import (
    RECORD_NAME,
    StructureFileError,
    StructureFiles,
    checksum,
    current_file,
    output_names,
    read_record,
    remove_left_folders,
    temporary_folder,
)

NAMES = output_names("plaques", "A")
TEMPLATE, MASKS = NAMES["curation"], NAMES["masks"]


def _config(out, names=("plaques",), samples=("A",), **inputs):
    """A configuration of these samples with these structure names and input files."""
    entries = [{"name": n, "image": "/data/stain.tif", "channel": "Ab", **inputs} for n in names]
    samples = [{"id": s, "transcriptomics": {"path": f"/data/{s}"}, "structures": entries}
               for s in samples]  # fmt: skip
    return Config.model_validate({"project": "t", "output_dir": str(out), "samples": samples})


def _run(out, config=None, content="anzu", names=(TEMPLATE, MASKS), figures=()):
    """One run of the step: write these files, return the findings' levels and messages."""
    files = StructureFiles(config or _config(out))
    files.start()
    for name in names:
        with files.writing(name) as path:
            path.write_text(content)
    if figures:
        with files.drawing() as fig_dir:
            for figure in figures:
                (fig_dir / figure).write_text(content)
    return [(f.level, f.message) for f in files.finish()]


def _tree(out):
    """Content of every file in the output folder, without the record."""
    return {p.relative_to(out).as_posix(): p.read_text() for p in sorted(out.rglob("*"))
            if p.is_file() and p != out / RECORD_NAME}  # fmt: skip


def _edit(out, name, text="edited"):
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(text)


def _stop_moving(monkeypatch, name):
    """Stop the run when this file is moved to its place (after it was recorded)."""

    def stop_at(move):
        def stop(source, target):
            if Path(target).name == Path(name).name:
                raise KeyboardInterrupt
            move(source, target)

        return stop

    for function in ("replace", "link"):
        monkeypatch.setattr(f"anzu.structure_files.os.{function}", stop_at(getattr(os, function)))


def test_own_files_are_replaced_and_stale_ones_removed(tmp_path):
    figures = ["structures_plaques_density.png", "structures_plaques_density.svg"]
    assert _run(tmp_path, names=[TEMPLATE, MASKS, NAMES["outlines"]], figures=figures) == []
    assert len(_tree(tmp_path)) == 5
    assert _run(tmp_path, names=[TEMPLATE], content="second") == []
    assert _tree(tmp_path) == {TEMPLATE: "second"}


def test_edited_files_survive_and_new_versions_do_not_pile_up(tmp_path):
    new, new2 = TEMPLATE.replace(".csv", "_new.csv"), TEMPLATE.replace(".csv", "_new2.csv")
    _run(tmp_path)
    _edit(tmp_path, TEMPLATE)
    for content in ("second", "third"):
        findings = _run(tmp_path, content=content)
        assert _tree(tmp_path) == {TEMPLATE: "edited", new: content, MASKS: content}
        assert findings[0][0] == "info" and TEMPLATE in findings[0][1]
        assert findings[1][0] == "warn" and new in findings[1][1]
    assert current_file(tmp_path, TEMPLATE) == tmp_path / new
    # The user edits the new one too: both survive.
    _edit(tmp_path, new, "edited too")
    for content in ("fourth", "fifth"):
        _run(tmp_path, content=content)
        assert _tree(tmp_path) == {TEMPLATE: "edited", new: "edited too", new2: content,
                                   MASKS: content}  # fmt: skip
    # Once the user removes the edited files, the usual name is used again.
    (tmp_path / TEMPLATE).unlink()
    (tmp_path / new).unlink()
    assert _run(tmp_path) == []
    assert _tree(tmp_path) == {TEMPLATE: "anzu", MASKS: "anzu"}


@pytest.mark.parametrize("field", ["curation", "stained_region", "polygons", "mask"])
def test_a_configured_input_stays_even_when_recorded_and_unchanged(tmp_path, field):
    out = tmp_path / "out"
    _run(out)
    # Given through a symbolic link to the output folder: the same file by another path.
    (tmp_path / "link").symlink_to(out)
    config = _config(out, **{field: str(tmp_path / "link" / TEMPLATE)})
    for content in ("second", "third"):
        findings = _run(out, config, content=content)
        assert (out / TEMPLATE).read_text() == "anzu"
        assert len(_tree(out)) == 3
        # On purpose, so for information only.
        assert {level for level, _ in findings} == {"info"}
        assert f"{TEMPLATE} (configured input)" in findings[0][1]
    # A configured _new file is not replaced either.
    new = TEMPLATE.replace(".csv", "_new.csv")
    _run(out, _config(out, **{field: str(out / new)}), content="fourth")
    assert (out / new).read_text() == "third" and (out / TEMPLATE).read_text() == "fourth"


def test_a_missing_configured_input_is_not_created(tmp_path):
    _run(tmp_path, _config(tmp_path, curation=str(tmp_path / TEMPLATE)))
    assert not (tmp_path / TEMPLATE).exists()


def test_a_folder_without_a_record_keeps_every_file(tmp_path):
    """Masks with the usual names too: nothing says that anzu wrote them."""
    other = "structures/masks/my_plaques.ome.tif"
    figures = ["figures/structures_plaques_density.png", "figures/structures_mine_density.png"]
    for name in (TEMPLATE, MASKS, NAMES["labels"], other, *figures):
        _edit(tmp_path, name, "mine")
    configured = _config(tmp_path, stained_region=str(tmp_path / NAMES["labels"]))
    outputs = [TEMPLATE, MASKS, NAMES["labels"]]
    new = [TEMPLATE.replace(".csv", "_new.csv"), MASKS.replace(".ome", "_new.ome"),
           NAMES["labels"].replace(".ome", "_new.ome")]  # fmt: skip
    # The second run replaces the _new files of the first one, so they do not pile up.
    for content, expected_level in (("first", "warn"), ("second", "info")):
        findings = _run(tmp_path, configured, content, outputs,
                        figures=["structures_plaques_density.png"])  # fmt: skip
        # Figures are the exception: they are redrawn in place.
        assert _tree(tmp_path) == (dict.fromkeys([*outputs, other, figures[1]], "mine")
                                   | dict.fromkeys([*new, figures[0]], content))  # fmt: skip
        level, message = findings[0]
        assert level == expected_level and ("no record" in message) == (content == "first")
        for name in (TEMPLATE, MASKS, f"{NAMES['labels']} (configured input)", other, figures[1]):
            assert name in message
        assert figures[0] not in message
        assert findings[1][0] == "warn" and all(name in findings[1][1] for name in new)
        for usual, name in zip(outputs, new, strict=True):
            assert current_file(tmp_path, usual) == tmp_path / name


@pytest.mark.parametrize("first_run", ["failed", "stopped", "corrupt record"])
def test_masks_stay_when_the_first_run_wrote_none(tmp_path, first_run):
    """The user's mask was there before the first run, which wrote no file.

    That run failed (for example, the stain was missing), stopped before its first file, or
    failed and its record was damaged afterwards.
    """
    _edit(tmp_path, MASKS, "mine")
    if first_run == "stopped":
        StructureFiles(_config(tmp_path)).start()
    else:
        _run(tmp_path, names=[])
    unreadable = {}
    if first_run == "corrupt record":
        damaged = (tmp_path / RECORD_NAME).read_text()[:-5]
        (tmp_path / RECORD_NAME).write_text(damaged)
        # The next run keeps a copy of the unreadable record for the user to look at.
        unreadable = {"structures/written_files_unreadable1.json": damaged}
    for content in ("second", "third"):
        _run(tmp_path, names=[MASKS], content=content)
        assert _tree(tmp_path) == {MASKS: "mine", MASKS.replace(".ome", "_new.ome"): content,
                                   **unreadable}  # fmt: skip
        assert (tmp_path / MASKS).read_text() == "mine"
        assert current_file(tmp_path, MASKS).read_text() == content


def test_a_users_mask_stays_after_it_is_no_longer_configured(tmp_path):
    """A mask the user put in the output folder and configured stays the user's own file."""
    _edit(tmp_path, MASKS, "mine")
    _run(tmp_path, _config(tmp_path, mask=str(tmp_path / MASKS)), names=[MASKS])
    _run(tmp_path, names=[MASKS])
    assert (tmp_path / MASKS).read_text() == "mine"


@pytest.mark.parametrize("configuring_run", ["finished", "stopped"])
def test_a_users_mask_configured_after_a_failed_first_run_stays_for_good(tmp_path, configuring_run):
    """Configuring it once shows that it is the user's own, also when taken out again.

    The run with the user's mask as input need not write a file or finish.
    """
    _edit(tmp_path, MASKS, "mine")
    _run(tmp_path, names=[])
    configured = _config(tmp_path, mask=str(tmp_path / MASKS))
    if configuring_run == "finished":
        _run(tmp_path, configured, names=[MASKS], content="second")
        assert (tmp_path / MASKS).read_text() == "mine"
    else:
        StructureFiles(configured).start()
    for content in ("third", "fourth"):
        _run(tmp_path, names=[MASKS], content=content)
        assert (tmp_path / MASKS).read_text() == "mine"
        assert current_file(tmp_path, MASKS).read_text() == content


def test_a_mask_written_in_this_run_is_not_replaced(tmp_path):
    """Two outputs with one name (also when the first has the content of the user's mask)."""
    _edit(tmp_path, MASKS, "mine")
    files = StructureFiles(_config(tmp_path))
    files.start()
    for content in ("mine", "second"):
        with files.writing(MASKS) as path:
            path.write_text(content)
    assert _tree(tmp_path) == {MASKS: "mine", MASKS.replace(".ome", "_new.ome"): "mine",
                               MASKS.replace(".ome", "_new2.ome"): "second"}  # fmt: skip


def test_a_link_or_a_folder_with_an_outputs_name_is_not_replaced(tmp_path):
    target = tmp_path / "elsewhere.ome.tif"
    target.write_text("mine")
    out = tmp_path / "out"
    (out / "structures/masks").mkdir(parents=True)
    (out / MASKS).symlink_to(target)
    (out / NAMES["labels"]).mkdir()
    _run(out, names=[MASKS, NAMES["labels"]])
    assert (out / MASKS).is_symlink() and target.read_text() == "mine"
    assert (out / NAMES["labels"]).is_dir()
    for name in (MASKS, NAMES["labels"]):
        assert (out / name.replace(".ome", "_new.ome")).read_text() == "anzu"


def test_a_configured_hard_link_to_an_output_is_not_replaced(tmp_path):
    """One file with two paths: found by the file itself, since the paths differ."""
    out = tmp_path / "out"
    _run(out)
    os.link(out / TEMPLATE, tmp_path / "curation.csv")
    findings = _run(out, _config(out, curation=str(tmp_path / "curation.csv")), content="second")
    assert (out / TEMPLATE).read_text() == "anzu"
    assert (out / TEMPLATE).samefile(tmp_path / "curation.csv")
    assert f"{TEMPLATE} (configured input)" in findings[0][1]


def _names_on_disk(out, folder):
    return sorted(p.name for p in (out / folder).iterdir())


def test_a_name_that_differs_in_case_is_not_replaced(tmp_path):
    """macOS and Windows open A_Plaques when asked for A_plaques: that is another name."""
    other, figure = MASKS.replace("plaques", "Plaques"), "structures_Plaques_density.png"
    _edit(tmp_path, other, "mine")
    _edit(tmp_path, f"figures/{figure}", "mine")
    _run(tmp_path, names=[MASKS], figures=[figure.lower()])
    assert "A_Plaques.ome.tif" in _names_on_disk(tmp_path, "structures/masks")
    assert (tmp_path / other).read_text() == "mine"
    assert figure in _names_on_disk(tmp_path, "figures")
    assert (tmp_path / "figures" / figure).read_text() == "mine"
    assert current_file(tmp_path, MASKS).read_text() == "anzu"


@pytest.mark.parametrize("users_mask", ["plaques", "Plaques", None])
def test_structure_names_that_differ_in_case(tmp_path, users_mask):
    """The second one of a run does not replace the first, with or without a user's mask.

    ``users_mask`` is the structure name of a mask the user put in the folder (or None).
    """
    if users_mask:
        _edit(tmp_path, output_names(users_mask, "A")["masks"], "mine")
    config = _config(tmp_path, ("plaques", "Plaques"))
    for run in range(2):
        files = StructureFiles(config)
        files.start()
        for name in ("plaques", "Plaques"):
            with files.writing(output_names(name, "A")["masks"]) as path:
                path.write_text(f"{name} {run}")
            with files.drawing() as fig_dir:
                (fig_dir / f"structures_{name}_density.png").write_text(f"{name} {run}")
        files.finish()
        for name in ("plaques", "Plaques"):
            mask = current_file(tmp_path, output_names(name, "A")["masks"])
            assert mask.read_text() == f"{name} {run}"
            stem = f"structures_{name}_density"
            figure = tmp_path / "figures" / f"{files.figure_names.get(stem, stem)}.png"
            assert figure.read_text() == f"{name} {run}"
        assert len(_names_on_disk(tmp_path, "structures/masks")) == (3 if users_mask else 2)
        assert len(_names_on_disk(tmp_path, "figures")) == 2


@pytest.mark.parametrize("moment", ["while writing", "before the move"])
@pytest.mark.parametrize("links", [True, False])
def test_a_file_saved_while_the_step_writes_is_kept(tmp_path, monkeypatch, moment, links):
    """The user saves a file under the output's name while the step writes its own.

    Either while the step still writes its file in the temporary folder (before it picks
    the name), or at the last moment: after the name was picked and recorded, just before
    the file is moved there. The user's file stays, and the step's goes to a ``_new`` name.
    """
    saved = []

    def save_first():
        if not saved:
            saved.append(MASKS)
            _edit(tmp_path, MASKS, "own")

    def save_before(move):
        # The step moves its file with a hard link or, without links, a replace; the user's
        # save comes just before the first attempt at the output's usual name.
        def wrapped(source, target):
            if Path(target).name == Path(MASKS).name:
                save_first()
            return move(source, target)

        return wrapped

    def no_links(source, target):  # a file system without hard links, such as exFAT
        raise OSError(errno.ENOTSUP, "not supported")

    if moment == "before the move":
        monkeypatch.setattr("anzu.structure_files.os.replace", save_before(os.replace))
        monkeypatch.setattr("anzu.structure_files.os.link",
                            save_before(os.link if links else no_links))  # fmt: skip
    elif not links:
        monkeypatch.setattr("anzu.structure_files.os.link", no_links)
    files = StructureFiles(_config(tmp_path))
    files.start()
    with files.writing(MASKS) as path:
        path.write_text("anzu")
        if moment == "while writing":
            save_first()
    findings = files.finish()
    assert saved
    assert _tree(tmp_path) == {MASKS: "own", MASKS.replace(".ome", "_new.ome"): "anzu"}
    assert current_file(tmp_path, MASKS).read_text() == "anzu"
    assert MASKS not in read_record(tmp_path)["files"] and MASKS in findings[0].message


def test_a_file_saved_while_the_last_run_is_cleared_is_kept(tmp_path, monkeypatch):
    """The user saves a file while the step reads it to see whether it changed."""
    _run(tmp_path)

    def save_after(path):
        digest = checksum(path)
        if path.name == Path(MASKS).name:
            _edit(tmp_path, MASKS, "user")
        return digest

    monkeypatch.setattr("anzu.structure_files.checksum", save_after)
    StructureFiles(_config(tmp_path)).start()
    assert _tree(tmp_path) == {MASKS: "user"}


def test_a_figure_saved_under_a_new_name_is_not_overwritten(tmp_path, monkeypatch):
    """The step stops with an error instead."""
    figure = "structures_plaques_density.png"
    _edit(tmp_path, f"figures/{figure}", "input")
    new = tmp_path / "figures" / "structures_plaques_density_new.png"
    files = StructureFiles(_config(tmp_path, mask=str(tmp_path / "figures" / figure)))
    files.start()
    save = files._save
    monkeypatch.setattr(files, "_save", lambda: (save(), new.write_text("user")))
    with pytest.raises(FileExistsError), files.drawing() as fig_dir:
        (fig_dir / figure).write_text("anzu")
    assert new.read_text() == "user"


def test_hidden_files_next_to_figures_are_not_recorded(tmp_path):
    """macOS writes a ._ file next to each file on exFAT drives; they made the record invalid."""
    figure = "structures_plaques_density.png"
    _run(tmp_path, figures=[figure, f"._{figure}"])
    assert f"figures/{figure}" in read_record(tmp_path)["files"]
    assert _run(tmp_path, content="second", figures=[figure, f"._{figure}"]) == []
    assert (tmp_path / "figures" / figure).read_text() == "second"


def test_figures_are_redrawn_in_place_unless_configured(tmp_path):
    figure = "structures_plaques_density.png"
    _run(tmp_path, figures=[figure, "structures_old.png"])
    _edit(tmp_path, f"figures/{figure}")
    _edit(tmp_path, "figures/structures_old.png")
    _run(tmp_path, figures=[figure])
    assert (tmp_path / "figures" / figure).read_text() == "anzu"
    assert (tmp_path / "figures" / "structures_old.png").read_text() == "edited"
    files = StructureFiles(_config(tmp_path, curation=str(tmp_path / "figures" / figure)))
    files.start()
    with files.drawing() as fig_dir:
        (fig_dir / figure).write_text("redrawn")
    assert (tmp_path / "figures" / figure).read_text() == "anzu"
    assert files.figure_names == {Path(figure).stem: f"{Path(figure).stem}_new"}
    assert (tmp_path / "figures" / "structures_plaques_density_new.png").read_text() == "redrawn"


@pytest.mark.parametrize("damage", ["", "{", "[]", '{"version": 99, "files": {}, "current": {}}',
                                    "outside"])  # fmt: skip
def test_an_unreadable_record_is_no_permission_to_replace(tmp_path, damage):
    out = tmp_path / "out"
    _run(out)
    if damage == "outside":  # a record that names a file outside the step's outputs
        victim = tmp_path / "victim.csv"
        victim.write_text("mine")
        data = {"version": 1, "files": {"../victim.csv": checksum(victim)}, "current": {}}
        damage = json.dumps(data)
    (out / RECORD_NAME).write_text(damage)
    with pytest.raises(StructureFileError, match="cannot be read"):
        current_file(out, MASKS)
    findings = _run(out, content="second")
    assert [level for level, _ in findings] == ["warn"] * 3
    assert "cannot be read" in findings[0][1] and MASKS in findings[1][1]
    assert "victim" not in damage or "unexpected path" in findings[0][1]
    expected = {TEMPLATE: "anzu", MASKS: "anzu", TEMPLATE.replace(".csv", "_new.csv"): "second",
                MASKS.replace(".ome", "_new.ome"): "second",
                "structures/written_files_unreadable1.json": damage}  # fmt: skip
    assert _tree(out) == expected
    _run(out, content="second")  # nothing is added on the next run
    assert _tree(out) == expected
    assert current_file(out, MASKS).read_text() == "second"
    assert not (tmp_path / "victim.csv").exists() or (tmp_path / "victim.csv").read_text() == "mine"


def test_an_interrupted_run_keeps_track_of_its_files(tmp_path, monkeypatch):
    _edit(tmp_path, "structures/mine.geojson", "mine")
    files = StructureFiles(_config(tmp_path))
    files.start()
    with files.writing(TEMPLATE) as path:
        path.write_text("first")

    # Stopped while writing the next file, and (below) between recording and moving one.
    with pytest.raises(KeyboardInterrupt), files.writing(NAMES["editing"]) as path:
        path.write_text("half")
        raise KeyboardInterrupt
    assert set(_tree(tmp_path)) == {"structures/mine.geojson", TEMPLATE}
    _stop_moving(monkeypatch, MASKS)
    with pytest.raises(KeyboardInterrupt), files.writing(MASKS) as path:
        path.write_text("first")
    monkeypatch.undo()
    assert MASKS in read_record(tmp_path)["files"] and not (tmp_path / MASKS).exists()
    # The user puts a file at the recorded path: its content differs, so it is kept.
    _edit(tmp_path, MASKS, "mine")
    _run(tmp_path, content="second")
    assert _tree(tmp_path) == {"structures/mine.geojson": "mine", MASKS: "mine",
                               MASKS.replace(".ome", "_new.ome"): "second",
                               TEMPLATE: "second"}  # fmt: skip


def test_the_folder_can_be_moved(tmp_path):
    _run(tmp_path / "out")
    shutil.move(tmp_path / "out", tmp_path / "moved")
    assert str(tmp_path) not in (tmp_path / "moved" / RECORD_NAME).read_text()
    assert current_file(tmp_path / "moved", MASKS) == tmp_path / "moved" / MASKS
    assert _run(tmp_path / "moved", content="second") == []
    assert set(_tree(tmp_path / "moved").values()) == {"second"}


def test_which_file_to_read(tmp_path):
    _edit(tmp_path, MASKS, "mine")
    _run(tmp_path, names=[TEMPLATE])
    # With a record, a kept file is not taken for a result of the last run.
    assert (tmp_path / MASKS).is_file() and current_file(tmp_path, MASKS) is None
    _edit(tmp_path, TEMPLATE)
    with pytest.raises(StructureFileError, match="changed after the structures step wrote it"):
        current_file(tmp_path, TEMPLATE)


def test_a_link_of_the_user_is_not_followed_or_replaced(tmp_path):
    _run(tmp_path / "out")
    target = tmp_path / "elsewhere.csv"
    shutil.move(tmp_path / "out" / TEMPLATE, target)
    (tmp_path / "out" / TEMPLATE).symlink_to(target)
    _run(tmp_path / "out", content="second")
    assert (tmp_path / "out" / TEMPLATE).is_symlink() and target.read_text() == "anzu"


def test_a_structure_name_ending_in_new_keeps_its_usual_file(tmp_path):
    names = ("plaques", "plaques_new")
    other = output_names("plaques_new", "A")["curation"]
    _edit(tmp_path, TEMPLATE)
    _run(tmp_path, _config(tmp_path, names), names=[TEMPLATE, other])
    assert current_file(tmp_path, other) == tmp_path / other
    assert current_file(tmp_path, TEMPLATE).name == "A_plaques_new2.csv"


def test_a_deleted_file_is_not_the_same_as_one_never_written(tmp_path):
    _run(tmp_path, names=[MASKS])
    assert current_file(tmp_path, TEMPLATE) is None  # not an output of the last run
    (tmp_path / MASKS).unlink()
    with pytest.raises(StructureFileError, match=f"{MASKS} is missing, although"):
        current_file(tmp_path, MASKS)
    # The same for a _new file, while the user's edited file has the usual name.
    _edit(tmp_path, MASKS)
    _run(tmp_path, names=[MASKS])
    new = current_file(tmp_path, MASKS)
    assert new.name == "A_plaques_new.ome.tif"
    new.unlink()
    with pytest.raises(StructureFileError, match=r"_new\.ome\.tif is missing"):
        current_file(tmp_path, MASKS)


@pytest.mark.parametrize("exists", [True, False])
def test_without_a_record_no_file_is_taken_for_the_current_version(tmp_path, exists):
    """The step always writes a record, so a file with the usual name may be the user's."""
    if exists:
        _edit(tmp_path, MASKS, "mine")
    with pytest.raises(StructureFileError, match="no record of the structures step"):
        current_file(tmp_path, MASKS)


def test_a_broken_link_at_an_outputs_name_is_kept(tmp_path):
    """For example a link to a drive that is not connected."""
    out, target = tmp_path / "out", tmp_path / "drive" / "mask.ome.tif"
    (out / "structures/masks").mkdir(parents=True)
    (out / MASKS).symlink_to(target)
    new = MASKS.replace(".ome", "_new.ome")
    for content in ("first", "second"):
        findings = _run(out, names=[MASKS], content=content)
        assert (out / MASKS).is_symlink() and not target.exists()
        assert _tree(out) == {new: content} and current_file(out, MASKS) == out / new
        assert MASKS in findings[0][1] and new in findings[1][1]
    # Also when the link replaced a file that anzu wrote.
    (out / new).unlink()
    (out / new).symlink_to(target)
    with pytest.raises(StructureFileError, match="is missing"):
        current_file(out, MASKS)
    _run(out, names=[MASKS], content="third")
    assert (out / new).is_symlink() and not target.exists()
    assert current_file(out, MASKS).read_text() == "third"


def test_an_unreadable_record_stays_until_a_new_one_replaces_it(tmp_path, monkeypatch):
    """It is copied, not moved: a stop in between must not leave a folder without a record."""
    _run(tmp_path)
    (tmp_path / RECORD_NAME).write_text("{")
    files = StructureFiles(_config(tmp_path))

    def stop():
        raise KeyboardInterrupt

    monkeypatch.setattr(files, "_save", stop)
    with pytest.raises(KeyboardInterrupt):
        files.start()
    assert (tmp_path / RECORD_NAME).read_text() == "{"
    assert (tmp_path / "structures/written_files_unreadable1.json").read_text() == "{"
    with pytest.raises(StructureFileError, match="cannot be read"):
        current_file(tmp_path, MASKS)


@pytest.mark.parametrize("name", [TEMPLATE, MASKS])
def test_a_file_that_cannot_be_opened_is_kept(tmp_path, name):
    """Without read permission nothing says whether it is still anzu's own."""
    _run(tmp_path)
    (tmp_path / name).chmod(0)
    try:
        with pytest.raises(StructureFileError, match=r"cannot be read \(Permission") as err:
            current_file(tmp_path, name)
        assert name in str(err.value)
        findings = _run(tmp_path, content="second")
        assert f"{name} (cannot be read)" in findings[0][1]
        assert current_file(tmp_path, name).read_text() == "second"
    finally:
        (tmp_path / name).chmod(0o600)
    assert (tmp_path / name).read_text() == "anzu"


@pytest.mark.parametrize("problem", ["permission", "broken link"])
def test_a_record_that_cannot_be_opened_is_set_aside(tmp_path, problem):
    _run(tmp_path)
    record = tmp_path / RECORD_NAME
    if problem == "permission":
        record.chmod(0)
    else:
        record.unlink()
        record.symlink_to(tmp_path / "missing.json")
    with pytest.raises(StructureFileError, match="cannot be read"):
        current_file(tmp_path, MASKS)
    findings = _run(tmp_path, content="second")
    assert "cannot be read" in findings[0][1] and "written_files_unreadable1" in findings[0][1]
    assert os.path.lexists(tmp_path / "structures" / "written_files_unreadable1.json")
    assert (tmp_path / MASKS).read_text() == "anzu"
    assert current_file(tmp_path, MASKS).read_text() == "second"
    (tmp_path / "structures" / "written_files_unreadable1.json").unlink()


#: Writes a file in a temporary folder of anzu, says so, and waits.
WRITER = """
import sys, time
from pathlib import Path
from anzu.structure_files import temporary_folder
with temporary_folder(Path(sys.argv[1])) as work:
    (work / "mask.ome.tif").write_text("large")
    print(work, flush=True)
    time.sleep(600)
"""


@pytest.fixture
def writer(tmp_path):
    """Another anzu process that is writing, and its temporary folder."""
    folder = tmp_path / "structures" / "masks"
    folder.mkdir(parents=True)
    process = subprocess.Popen([sys.executable, "-c", WRITER, str(folder)],
                               stdout=subprocess.PIPE, text=True)  # fmt: skip
    yield process, Path(process.stdout.readline().strip())
    process.kill()
    process.wait()
    process.stdout.close()


def test_temporary_folders_of_a_killed_run_are_removed(tmp_path, writer):
    process, work = writer
    assert work.parent == tmp_path / "structures" / "masks"
    mine = [tmp_path / "structures" / ".tmp_mine", tmp_path / "structures" / "my_folder"]
    for path in mine:
        path.mkdir()
        (path / "mask.ome.tif").write_text("mine")
    # A link with such a name was not made by anzu, and what a folder links to is not its own.
    link = work.with_name(f"{work.name}_link")
    link.symlink_to(mine[0])
    (work / "link").symlink_to(mine[1])
    assert remove_left_folders(tmp_path, "structures") == []
    assert (work / "mask.ome.tif").is_file(), "the folder of a running process was removed"
    process.kill()
    process.wait()
    assert remove_left_folders(tmp_path, "structures") == []
    assert not work.exists() and link.is_symlink()
    assert all((path / "mask.ome.tif").read_text() == "mine" for path in mine)


def test_a_temporary_folder_that_cannot_be_removed_is_reported(tmp_path, writer):
    process, work = writer
    process.kill()
    process.wait()
    work.parent.chmod(0o500)
    try:
        (finding,) = remove_left_folders(tmp_path, "structures")
    finally:
        work.parent.chmod(0o700)
    assert finding.level == "warn" and finding.check == "structures"
    assert f"structures/masks/{work.name} (Permission denied)" in finding.message
    # Without its lock, nothing says whether the folder is in use: it stays.
    (work / ".lock").unlink(missing_ok=True)
    (finding,) = remove_left_folders(tmp_path, "structures")
    assert work.is_dir() and f"{work.name} (no lock file" in finding.message


def test_a_file_system_without_locks_can_be_written_to(tmp_path, monkeypatch):
    """Such as some network drives. Nothing is removed there, since it may be in use."""
    (tmp_path / "structures").mkdir()

    def no_locks(file, operation):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    with monkeypatch.context() as patch:
        patch.setattr("anzu.structure_files.fcntl.flock", no_locks)
        with temporary_folder(tmp_path / "structures") as work:
            assert remove_left_folders(tmp_path, "structures")[0].level == "warn"
            assert work.is_dir()
        assert not work.exists()
    with monkeypatch.context() as patch:
        patch.setattr("anzu.structure_files.fcntl.flock", no_locks)
        with temporary_folder(tmp_path / "structures") as work:
            patch.undo()  # another computer that does have locks for this drive
            assert remove_left_folders(tmp_path, "structures")[0].level == "warn"
            assert work.is_dir()


def test_a_folder_that_is_not_locked_yet_is_not_removed(tmp_path, monkeypatch):
    """Another process cleans up just before this one locks its new folder."""
    (tmp_path / "structures").mkdir()
    flock, cleaned = fcntl.flock, []

    def clean_first(file, operation):
        if not cleaned:
            cleaned.append(True)
            remove_left_folders(tmp_path, "structures")
        flock(file, operation)

    monkeypatch.setattr("anzu.structure_files.fcntl.flock", clean_first)
    with temporary_folder(tmp_path / "structures") as work:
        (work / "mask.ome.tif").write_text("large")
        assert remove_left_folders(tmp_path, "structures") == []  # it is locked now
        assert (work / "mask.ome.tif").is_file()


def test_the_step_writes_in_recognizable_temporary_folders(tmp_path):
    files = StructureFiles(_config(tmp_path))
    files.start()
    with files.writing(MASKS) as path:
        path.write_text("anzu")
        assert path.parent.name.startswith(".anzu_tmp_")
    with files.drawing() as fig_dir:
        (fig_dir / "structures_plaques_density.png").write_text("anzu")
        assert fig_dir.name.startswith(".anzu_tmp_")
    files.finish()
    assert set(_tree(tmp_path)) == {MASKS, "figures/structures_plaques_density.png"}
