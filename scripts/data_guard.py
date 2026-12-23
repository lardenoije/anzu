r"""Data guard: keep local data out of the anzu repository.

During development, anzu was tested on local data. Neither that data nor anything derived
from it belongs in the repository. This script checks for it. It runs:

- as a pre-commit hook on every staged file (`.pre-commit-config.yaml`);
- as a commit-msg hook on every commit message;
- in continuous integration (CI) on every tracked file (`--ci --all`).

What it blocks:

1. Data and binary formats (images, matrices, AnnData and MuData files, Parquet, R data,
   notebooks, office documents, archives), anywhere in the repository. The only exceptions
   are the logo files listed by exact path in `ALLOWED_FILES`; every other rule still
   applies to them.
2. Tables (.csv, .tsv) outside `tests/` and `examples/`.
3. Files larger than 1 MB.
4. Absolute home-directory paths (for example /Users/<name>/ or C:\Users\<name>\),
   which reveal where local data is kept.
5. Private strings (sample names, donor IDs, project names, path fragments) listed in a
   local deny-list. The deny-list is kept in `.git/info/anzu-denylist`, a location git never
   commits, so the list itself cannot leak. Without it the hook refuses every commit (it
   "fails closed"), except in CI where the list cannot exist.

Deny-list format: one entry per line; blank lines and lines starting with `#` are ignored.
Entries are matched case-insensitively. Where a letter meets a digit, separators are
allowed, so the entry `sample12` also matches `Sample 12`, `sample_12` and `SAMPLE-12`. An
entry starting with `re:` is used as a regular expression as written.

Exceptions: `allow:<file>:<line>` in the deny-list lets one exact line of one file through,
for example a co-author's name in a citation. The file is the exact path from the repository
root, and the line must be identical apart from spaces at its start and end. Exceptions only
apply to the deny-list check of file contents; file names, commit messages and every other
rule are still checked. They are kept in the deny-list because they contain private strings.

The script uses only the Python standard library, so it runs without the anzu environment.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# ---- Rules --------------------------------------------------------------------------------

#: File name endings that are never allowed. Checked against the lower-case file name, so
#: multi-part endings such as `.ome.tif` and `.csv.gz` are covered by their last part too.
BLOCKED_SUFFIXES: tuple[str, ...] = (
    # images
    ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".czi", ".qptiff",
    ".ndpi", ".svs", ".vsi", ".mrxs", ".nd2", ".lif",
    # single-cell and spatial data containers
    ".h5", ".hdf5", ".h5ad", ".h5mu", ".loom", ".zarr", ".parquet", ".feather", ".arrow",
    ".mtx", ".npy", ".npz", ".pkl", ".pickle", ".rds", ".rdata", ".rda", ".xenium",
    ".qpdata", ".qpproj",
    # notebooks (their stored outputs are the most common way data leaks into git)
    ".ipynb",
    # office documents and PDFs
    ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".pdf",
    # archives and compressed files (contents cannot be checked)
    ".zip", ".gz", ".bz2", ".xz", ".tar", ".7z",
)  # fmt: skip

#: Files exempt from rule 1, by exact path from the repository root: the project logo
#: (vector graphics with no data in them), used by README.md and the documentation site.
#: Size, home-directory paths and the deny-list are still checked. Adding a file here is a
#: deliberate decision; a folder or pattern is never allowed.
ALLOWED_FILES: tuple[str, ...] = (
    "docs/logo/anzu-mark.svg",
    "docs/logo/anzu-lockup-light.svg",
    "docs/logo/anzu-lockup-dark.svg",
)

#: Tables are only allowed in these top-level folders (small synthetic fixtures and examples).
TABLE_SUFFIXES: tuple[str, ...] = (".csv", ".tsv")
TABLE_ALLOWED_DIRS: tuple[str, ...] = ("tests", "examples")

#: Maximum file size in bytes (1 MB).
MAX_BYTES: int = 1_000_000

#: Absolute paths into a home directory. Built from parts so this file does not match itself.
HOME_PATH_PATTERN: re.Pattern[str] = re.compile(
    r"(?:/" + "Users" + r"/|/" + "home" + r"/|[A-Za-z]:\\\\?" + "Users" + r"\\\\?)"
    r"[A-Za-z0-9._-]+",
)

#: Name of the deny-list file inside the git directory (`.git/info/`).
DENYLIST_NAME: str = "anzu-denylist"

#: Start of a deny-list line that defines an exception instead of a private string.
ALLOW_PREFIX: str = "allow:"


# ---- Helpers ------------------------------------------------------------------------------


def git_dir() -> Path:
    """Return the path of the repository's shared git directory (usually `.git`).

    Returns
    -------
    Path
        Absolute path of the git directory, also correct inside git worktrees.
    """
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(out.stdout.strip())


def tracked_files() -> list[Path]:
    """List every file tracked by git in the current repository.

    Returns
    -------
    list of Path
        Paths relative to the repository root.
    """
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    return [Path(line) for line in out.stdout.splitlines() if line]


def entry_to_pattern(entry: str) -> re.Pattern[str]:
    """Turn one deny-list entry into a case-insensitive regular expression.

    Parameters
    ----------
    entry
        A plain string, or a regular expression prefixed with `re:`.

    Returns
    -------
    re.Pattern
        For plain strings: the escaped string, with optional separators (spaces,
        underscores, dashes) allowed wherever a letter meets a digit.
    """
    if entry.startswith("re:"):
        return re.compile(entry[3:], re.IGNORECASE)
    parts = re.split(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", entry)
    return re.compile(r"[\s_-]*".join(re.escape(p) for p in parts), re.IGNORECASE)


def load_denylist(path: Path) -> list[re.Pattern[str]]:
    """Read the deny-list file.

    Parameters
    ----------
    path
        Path to the deny-list (one entry per line, `#` for comments).

    Returns
    -------
    list of re.Pattern
        One compiled pattern per entry.
    """
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith(("#", ALLOW_PREFIX)):
            entries.append(entry_to_pattern(line))
    return entries


def load_exceptions(path: Path) -> set[tuple[str, str]]:
    """Read the exceptions (`allow:<file>:<line>`) from the deny-list file.

    Parameters
    ----------
    path
        Path to the deny-list.

    Returns
    -------
    set of (str, str)
        Pairs of file path (from the repository root, forward slashes) and allowed line
        (without spaces at its start and end). Incomplete entries are ignored, so a typing
        mistake never allows anything.
    """
    exceptions = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(ALLOW_PREFIX):
            # Split at the first colon only: the allowed line may contain colons itself.
            file, _, allowed = line.removeprefix(ALLOW_PREFIX).partition(":")
            if file.strip() and allowed.strip():
                exceptions.add((file.strip(), allowed.strip()))
    return exceptions


def check_text(
    label: str,
    text: str,
    denylist: list[re.Pattern[str]],
    allowed_lines: frozenset[str] = frozenset(),
) -> list[str]:
    """Check a piece of text for home-directory paths and deny-listed strings.

    Parameters
    ----------
    label
        How to name the text in messages (a file name, or "commit message").
    text
        The text to check.
    denylist
        Compiled deny-list patterns (empty in CI).
    allowed_lines
        Lines (without spaces at start and end) that skip the deny-list, but not the check
        for home-directory paths.

    Returns
    -------
    list of str
        One message per problem found; empty if the text is clean.
    """
    problems = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if HOME_PATH_PATTERN.search(line):
            problems.append(f"{label}:{lineno}: absolute home-directory path")
        if line.strip() in allowed_lines:
            continue
        for pattern in denylist:
            if pattern.search(line):
                problems.append(f"{label}:{lineno}: matches deny-list entry {pattern.pattern!r}")
    return problems


def check_file(
    path: Path,
    denylist: list[re.Pattern[str]],
    skip_text: bool,
    exceptions: set[tuple[str, str]] | None = None,
) -> list[str]:
    """Run every rule on one file.

    Parameters
    ----------
    path
        File path relative to the repository root.
    denylist
        Compiled deny-list patterns (empty in CI).
    skip_text
        True for this script itself: its rules describe paths, so its text is not checked
        for home-directory paths (its file type, size and the deny-list still are).
    exceptions
        Pairs of file path and allowed line, from `load_exceptions`.

    Returns
    -------
    list of str
        One message per problem found; empty if the file is allowed.
    """
    problems = []
    name = path.name.lower()
    parts_lower = [p.lower() for p in path.parts]

    # Rule 1: data and binary formats, including anything inside a .zarr folder. The exact
    # paths in ALLOWED_FILES are exempt (compared as written, with forward slashes).
    blocked = name.endswith(BLOCKED_SUFFIXES) or any(p.endswith(".zarr") for p in parts_lower[:-1])
    if blocked and path.as_posix() not in ALLOWED_FILES:
        problems.append(f"{path}: data or binary format is not allowed in the repository")

    # Rule 2: tables only in tests/ and examples/.
    if name.endswith(TABLE_SUFFIXES) and parts_lower[0] not in TABLE_ALLOWED_DIRS:
        problems.append(f"{path}: tables are only allowed in {', '.join(TABLE_ALLOWED_DIRS)}/")

    # The path itself may contain a private string (for example a sample name).
    for pattern in denylist:
        if pattern.search(str(path)):
            problems.append(f"{path}: file name matches deny-list entry {pattern.pattern!r}")

    if not path.is_file():  # deleted or renamed files are passed by git; nothing to read
        return problems

    # Rule 3: size.
    size = path.stat().st_size
    if size > MAX_BYTES:
        problems.append(f"{path}: {size / 1e6:.1f} MB is over the 1 MB limit")

    # Rules 4 and 5: text content. Binary bytes are decoded leniently so that private
    # strings inside unknown binary files are still found.
    text = path.read_bytes().decode("utf-8", errors="replace")
    allowed_lines = frozenset(line for file, line in exceptions or () if file == path.as_posix())
    for problem in check_text(str(path), text, denylist, allowed_lines):
        if skip_text and "home-directory" in problem:
            continue
        problems.append(problem)
    return problems


# ---- Entry point --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    """Run the data guard.

    Parameters
    ----------
    argv
        Command-line arguments (defaults to `sys.argv[1:]`).

    Returns
    -------
    int
        0 when everything is allowed, 1 when something was blocked.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="files to check (staged files)")
    parser.add_argument("--all", action="store_true", help="check every tracked file")
    parser.add_argument(
        "--ci", action="store_true", help="CI mode: no deny-list (it only exists locally)"
    )
    parser.add_argument("--commit-msg", type=Path, help="check this commit message file")
    parser.add_argument(
        "--denylist", type=Path, help="deny-list path (default: .git/info/anzu-denylist)"
    )
    args = parser.parse_args(argv)

    # Load the deny-list, failing closed when it is missing outside CI.
    denylist: list[re.Pattern[str]] = []
    exceptions: set[tuple[str, str]] = set()
    if not args.ci:
        path = args.denylist or git_dir() / "info" / DENYLIST_NAME
        if not path.is_file():
            print(
                f"data guard: deny-list not found at {path}.\n"
                "Create it (one private string per line) or link it from the private folder,\n"
                "for example:  ln -s <private folder>/denylist.txt .git/info/anzu-denylist\n"
                "Commits are refused until it exists.",
                file=sys.stderr,
            )
            return 1
        denylist = load_denylist(path)
        exceptions = load_exceptions(path)

    problems: list[str] = []
    if args.commit_msg is not None:
        message = args.commit_msg.read_text(encoding="utf-8", errors="replace")
        # Lines starting with # are git's own comments and are not part of the message.
        message = "\n".join(line for line in message.splitlines() if not line.startswith("#"))
        problems += check_text("commit message", message, denylist)

    files = tracked_files() if args.all else args.files
    this_script = Path(__file__).resolve()
    for file in files:
        is_self = file.resolve() == this_script
        problems += check_file(file, denylist, skip_text=is_self, exceptions=exceptions)

    if problems:
        print("data guard: blocked", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            "See docs/development.md. Do not bypass this check with --no-verify.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
