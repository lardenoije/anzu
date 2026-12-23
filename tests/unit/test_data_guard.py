"""The data guard must block data files and private strings, and fail closed."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

GUARD_PATH = Path(__file__).parents[2] / "scripts" / "data_guard.py"
spec = importlib.util.spec_from_file_location("data_guard", GUARD_PATH)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """An empty git repository with a deny-list, as the current directory."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / ".git" / "info").mkdir(exist_ok=True)
    (tmp_path / ".git" / "info" / "anzu-denylist").write_text(
        "# comment\n\nsample12\nsecretproject\nre:\\bzebra\\b\n"
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def write(path: Path, content: str | bytes = "x = 1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return path.relative_to(Path.cwd())


def test_clean_file_passes(repo):
    assert guard.main([str(write(repo / "src" / "ok.py"))]) == 0


@pytest.mark.parametrize(
    "name",
    ["image.ome.tif", "data.h5ad", "x.h5mu", "t.parquet", "obj.rds", "nb.ipynb", "a.csv.gz",
     "slides.pptx", "plot.png"],
)  # fmt: skip
def test_data_formats_are_blocked(repo, name):
    assert guard.main([str(write(repo / "tests" / name, b"\x00"))]) == 1


def test_only_the_listed_logo_files_are_exempt(repo):
    svg = '<svg xmlns="http://www.w3.org/2000/svg"/>\n'
    assert guard.main([str(write(repo / "docs" / "logo" / "anzu-mark.svg", svg))]) == 0
    # Any other image, also next to the logo or under another name, stays blocked.
    assert guard.main([str(write(repo / "docs" / "logo" / "other.svg", svg))]) == 1
    assert guard.main([str(write(repo / "docs" / "logo" / "anzu-mark.png", b"\x00"))]) == 1
    assert guard.main([str(write(repo / "logo" / "anzu-mark.svg", svg))]) == 1


def test_logo_files_still_get_the_text_checks(repo):
    svg = "<svg><title>sample12</title></svg>\n"
    assert guard.main([str(write(repo / "docs" / "logo" / "anzu-mark.svg", svg))]) == 1


def test_files_inside_zarr_folders_are_blocked(repo):
    assert guard.main([str(write(repo / "x.zarr" / "zarr.json", "{}"))]) == 1


def test_tables_only_in_tests_and_examples(repo):
    assert guard.main([str(write(repo / "tests" / "fixture.csv", "a,b\n1,2\n"))]) == 0
    assert guard.main([str(write(repo / "docs" / "table.csv", "a,b\n1,2\n"))]) == 1


def test_large_files_are_blocked(repo):
    assert guard.main([str(write(repo / "big.py", "#" * 1_100_000))]) == 1


@pytest.mark.parametrize("text", ["sample12", "Sample 12", "SAMPLE_12", "sample-12"])
def test_denylisted_strings_with_separators(repo, text):
    assert guard.main([str(write(repo / "notes.md", f"see {text} here\n"))]) == 1


def test_regex_entries(repo):
    assert guard.main([str(write(repo / "a.md", "a zebra\n"))]) == 1
    assert guard.main([str(write(repo / "b.md", "zebras\n"))]) == 0


def test_denylisted_file_name(repo):
    assert guard.main([str(write(repo / "secretproject_notes.md", "nothing\n"))]) == 1


@pytest.mark.parametrize(
    "text", ["/" + "Users/someone/data", "/" + "home/someone/x", "C:\\" + "Users\\someone\\x"]
)
def test_home_directory_paths(repo, text):
    assert guard.main([str(write(repo / "a.md", f"path {text}\n"))]) == 1


def test_exception_allows_one_line_in_one_file(repo):
    denylist = repo / ".git" / "info" / "anzu-denylist"
    denylist.write_text(denylist.read_text() + "allow:CITE.cff:- name: Zebra\n")
    assert guard.main([str(write(repo / "CITE.cff", "authors:\n  - name: Zebra\n"))]) == 0
    # Any other line, file, file name or commit message with the string stays blocked.
    assert guard.main([str(write(repo / "CITE.cff", "  - name: Zebra 2\n"))]) == 1
    assert guard.main([str(write(repo / "CITE.cff", "- name: Zebra\n# zebra\n"))]) == 1
    assert guard.main([str(write(repo / "docs" / "CITE.cff", "- name: Zebra\n"))]) == 1
    assert guard.main([str(write(repo / "zebra.md", "nothing\n"))]) == 1
    assert guard.main(["--commit-msg", str(write(repo / "MSG", "- name: Zebra\n"))]) == 1


@pytest.mark.parametrize("entry", ["allow:a.md", "allow:a.md:", "allow::zebra", "allow:"])
def test_incomplete_exceptions_allow_nothing(repo, entry):
    denylist = repo / ".git" / "info" / "anzu-denylist"
    denylist.write_text(denylist.read_text() + entry + "\n")
    assert guard.main([str(write(repo / "a.md", "zebra\n"))]) == 1


def test_missing_denylist_fails_closed(repo):
    (repo / ".git" / "info" / "anzu-denylist").unlink()
    assert guard.main([str(write(repo / "ok.py"))]) == 1


def test_ci_mode_needs_no_denylist_but_still_blocks_formats(repo):
    (repo / ".git" / "info" / "anzu-denylist").unlink()
    assert guard.main(["--ci", str(write(repo / "ok.md", "sample12\n"))]) == 0
    assert guard.main(["--ci", str(write(repo / "d.h5ad", b"\x00"))]) == 1


def test_commit_message(repo):
    msg = write(repo / "MSG", "Add check for Sample 12\n# git comment about zebra\n")
    assert guard.main(["--commit-msg", str(msg)]) == 1
    clean = write(repo / "MSG2", "Add check\n# sample12 in a git comment is ignored\n")
    assert guard.main(["--commit-msg", str(clean)]) == 0


def test_guard_script_passes_its_own_check(repo):
    # The guard's own source describes home paths; it must not block itself.
    assert guard.main(["--ci", str(GUARD_PATH)]) == 0
