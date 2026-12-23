# Development

How to set up a development copy of anzu on macOS or Linux.

## Environment

anzu needs Python 3.12 or later; development uses 3.13 (scanpy 1.13 requires it). With
miniforge (conda and mamba):

```bash
mamba env create -f environment.yml
mamba activate anzu
```

This installs anzu in editable mode with its development tools (pytest, ruff, pre-commit).
After changing `pyproject.toml`, update with `mamba env update -f environment.yml --prune`.

## Checks before every commit

```bash
pre-commit install
```

This installs two git hooks, which run on every commit:

- **Data guard** (`scripts/data_guard.py`): blocks data and image formats, notebooks, office
  documents, archives, tables outside `tests/` and `examples/`, files over 1 MB, absolute
  home-directory paths, and private strings from a local deny-list. It also checks the
  commit message. The only images allowed are the three logo files, listed by exact path in
  `ALLOWED_FILES`; their size and text are still checked.
- **ruff**: linting and formatting.

The deny-list holds strings that must never appear in the repository (sample names, donor
IDs, project names, path fragments). It lives in `.git/info/anzu-denylist`, which git never
commits. Keep the real list in a private folder and link it:

```bash
ln -s /path/to/private/denylist.txt .git/info/anzu-denylist
```

Without the deny-list the hook refuses every commit. One entry per line; `#` starts a
comment; matching ignores case and allows spaces, underscores or dashes where a letter meets
a digit (`sample12` also matches `Sample 12`); `re:` starts a regular expression.

`allow:<file>:<line>` in the same list is an exception: it lets one exact line of one file
through, for example a co-author's name in `CITATION.cff`. The string stays blocked everywhere
else, including in file names and commit messages.

Never bypass the hooks (`git commit --no-verify`). CI repeats the
format and path checks on every push, but it cannot check the private deny-list.

## Tests

```bash
pytest                      # all tests (about half an hour)
pytest tests/unit           # unit tests only (a few minutes)
```

On GitHub, a push that changes only documentation (`docs/`, README, changelog, citation file, license) skips the full tests; the data guard, the package build and the check of the README's links always run.

The Seurat export is tested from both sides: `tests/integration/test_m7_commands.py` builds
an export from synthetic data, runs `r/anzu_to_seurat.R`, and then runs the R tests in
`r/tests/testthat` against the object. Tests of runs with one modality and of structures build
one too. These parts are skipped when R with Seurat, anndataR, rhdf5 and
testthat is not installed, except in the `r-export` job of continuous integration, which sets
`ANZU_REQUIRE_R` so they must run.

Test data is generated in code by `anzu.synthetic`: a miniature Xenium output folder and a
matching protein OME-TIFF with known per-cell values. No test reads real data.

## Documentation site

The site is built with [MkDocs](https://www.mkdocs.org) and the [Material](https://squidfunk.github.io/mkdocs-material/) theme from the pages in `docs/`, configured in `mkdocs.yml`. The Python API pages are generated from the docstrings by [mkdocstrings](https://mkdocstrings.github.io). Install the `docs` extra, then build or preview:

```bash
pip install -e ".[docs]"
mkdocs build --strict    # writes site/ (not committed); warnings such as broken links fail
mkdocs serve             # preview at http://127.0.0.1:8000, rebuilt on every change
```

Three things are filled in while the site is built, by hooks in `scripts/mkdocs_hooks.py`, so nothing has to be kept in step by hand:

- the home page is `README.md`, with its links rewritten for the site;
- the configuration reference shows the template of `anzu init`, generated from the configuration models;
- Sphinx-style references in docstrings (``:func:`anzu.geometry.rasterize_rings` ``) become links to the API pages, or plain code when the object has no entry there.

Docstrings are rendered as Markdown. A paragraph or list inside a numbered item needs four spaces of indentation and a blank line before it; otherwise it is rendered as part of the surrounding text.

The `docs` workflow (`.github/workflows/docs.yml`) builds the site in strict mode on every push and pull request, and publishes it to GitHub Pages from `main`, on every push or when started by hand (Actions, docs, Run workflow). Publishing needs, once, in the repository settings: Pages, Build and deployment, Source "GitHub Actions".

### Logo

The logo files are in `docs/logo/`: the mark (`anzu-mark.svg`, also the site's favicon) and the mark with the name for light and dark backgrounds (`anzu-lockup-light.svg`, `anzu-lockup-dark.svg`). The README shows the lockup that matches GitHub's light or dark mode; on the site, a hook shows the one that matches the site's own toggle. The colors are teal `#14918F` (protein, solid) and amber `#E58A2E` (RNA, dots), with text `#1F2328` on light and `#E6EDF3` on dark backgrounds. Other formats (PNG, single-color versions, a favicon in ICO format) are kept outside the repository, because the data guard blocks images; adding one means adding its exact path to `ALLOWED_FILES` in `scripts/data_guard.py`.

The Material theme's maintainers have announced its end of life for 05/05/2027 and name Zensical as its successor, which reads the same `mkdocs.yml`. Until then the site builds as it is; moving is a later decision.

## Releasing

A release is a GitHub release with a tag `vX.Y.Z`. Publishing it starts two things: the `release` workflow (`.github/workflows/release.yml`) builds the package, checks that the README renders on PyPI, and uploads it to PyPI through trusted publishing; and Zenodo, once the repository is enabled there, archives the release and gives it a DOI (digital object identifier).

1. Set the version in `pyproject.toml` and `CITATION.cff` (also `date-released`, in the ISO format YYYY-MM-DD that the citation format requires).
2. Move the changelog entries under a heading with the version and the date (DD/MM/YYYY).
3. Merge to `main` and check that CI and the documentation build pass.
4. On GitHub: Releases, Draft a new release, tag `vX.Y.Z` on `main`, the changelog entries as the description, Publish. The workflow stops if the tag does not match the version in `pyproject.toml`.

Zenodo takes the title, authors, license and description from `CITATION.cff`, which also drives GitHub's "Cite this repository". There is no `.zenodo.json`, because Zenodo would then ignore `CITATION.cff`. The DOI in `CITATION.cff` and the README stands for all versions, so it stays the same.
