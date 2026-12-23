"""Command-line interface (CLI) for anzu.

Every command reads the configuration file, writes its outputs to ``output_dir`` and
rebuilds ``report.html``. Exit codes: 0 when no check failed, 1 when a check failed, 2 when
the configuration is invalid.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

# anzu only reads the input HDF5 files (the Xenium count matrix). HDF5 locks a file even for
# reading, so two anzu commands on the same Xenium folder at the same time fail with
# "unable to lock file". Turn locking off unless the user has set it. Outputs are written
# to each run's own folder, so no two anzu commands write the same HDF5 file.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import typer

from anzu import __version__
from anzu.config import ConfigError, load_config, render_template
from anzu.findings import Finding

app = typer.Typer(
    name="anzu",
    help="Combine spatial transcriptomics and protein imaging of the same tissue section.",
    no_args_is_help=True,
    add_completion=False,
)

#: Console markers per finding level.
_MARK = {"fail": "FAIL", "warn": "WARN", "pass": "ok  ", "info": "info"}


def _print_version(value: bool) -> None:
    """Print the installed version and stop, when `--version` is given.

    Parameters
    ----------
    value
        True when the user passed `--version`.
    """
    if value:
        typer.echo(f"anzu {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_print_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """Combine spatial transcriptomics and protein imaging of the same tissue section."""


def _load(config_path: Path):  # noqa: ANN202  (returns Config; imported lazily)
    """Load the configuration or exit with code 2 and a readable message.

    Parameters
    ----------
    config_path
        Configuration file.

    Returns
    -------
    Config
        The validated configuration.
    """
    try:
        return load_config(config_path)
    except ConfigError as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(2) from err


def _print_findings(findings: list[Finding]) -> None:
    """Print findings grouped by sample, most severe first.

    Parameters
    ----------
    findings
        Findings to print.
    """
    order = ["fail", "warn", "pass", "info"]
    samples = list(dict.fromkeys(f.sample for f in findings))
    for sample in samples:
        typer.echo(f"\n{sample or 'all samples'}")
        for f in sorted(
            (f for f in findings if f.sample == sample), key=lambda f: order.index(f.level)
        ):
            typer.echo(f"  {_MARK[f.level]}  {f.check}: {f.message}")


def _finish(findings: list[Finding], output_dir: Path) -> None:
    """Print the findings and the report location, and exit 1 if a check failed.

    Parameters
    ----------
    findings
        All findings of the command.
    output_dir
        Output folder (for the report path).
    """
    _print_findings(findings)
    typer.echo(f"\nReport: {Path(output_dir) / 'report.html'}")
    if any(f.level == "fail" for f in findings):
        raise typer.Exit(1)


@app.command()
def init(
    path: Annotated[Path, typer.Argument(help="Where to write the template.")] = Path("anzu.yaml"),
    force: Annotated[bool, typer.Option("--force", help="Overwrite an existing file.")] = False,
) -> None:
    """Write a commented configuration template with every setting and its default."""
    if path.exists() and not force:
        typer.echo(f"{path} exists; use --force to overwrite it", err=True)
        raise typer.Exit(1)
    path.write_text(render_template(), encoding="utf-8")
    typer.echo(f"Wrote {path}. Fill in project, output_dir and the samples.")


@app.command()
def inspect(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Read the metadata of every input and check that they fit together (fast)."""
    from anzu.steps import run_inspect  # heavy imports only when a command runs

    cfg = _load(config)
    results = run_inspect(cfg)
    _finish([f for r in results for f in r.findings], cfg.output_dir)


@app.command("qc-registration")
def qc_registration(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Check how well the protein image lines up with the Xenium image (DAPI against DAPI)."""
    from anzu.steps import run_qc_registration

    cfg = _load(config)
    run = run_qc_registration(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def quantify(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Measure protein intensities per cell, nucleus and cytoplasm, for every channel."""
    from anzu.steps import run_quantify

    cfg = _load(config)
    run = run_quantify(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def qc(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Run the quality control checks: cell IDs and coordinates, channels and cell filters."""
    from anzu.steps import run_qc

    cfg = _load(config)
    result = run_qc(cfg)
    _finish([f for i in result.inputs for f in i.findings] + result.findings, cfg.output_dir)


@app.command()
def structures(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Find stained structures (such as plaques) and measure each cell's distance to them."""
    from anzu.steps import run_structures

    cfg = _load(config)
    run = run_structures(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def agreement(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Compare RNA and protein for the configured marker pairs, per sample and compartment."""
    from anzu.steps import run_agreement

    cfg = _load(config)
    run = run_agreement(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def integrate(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Normalize, cluster each modality and both together, compare, and write anzu.h5mu."""
    from anzu.steps import run_integrate

    cfg = _load(config)
    run = run_integrate(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def proximity(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Count cells of each cluster and transcripts of each gene by distance to structures."""
    from anzu.steps import run_proximity

    cfg = _load(config)
    run = run_proximity(cfg)
    _finish([f for i in run.inputs for f in i.findings] + run.findings, cfg.output_dir)


@app.command()
def export(
    config: Annotated[Path, typer.Argument(help="Configuration file.")],
    to: Annotated[list[str], typer.Option("--to", help="seurat or spatialdata (repeatable).")],
) -> None:
    """Write a Seurat object (R) or a SpatialData store (Python) from the integrate results."""
    from anzu.export import run_export

    cfg = _load(config)
    unknown = [t for t in to if t not in ("seurat", "spatialdata")]
    if unknown:
        typer.echo(f"export: unknown target {', '.join(unknown)}; use seurat or spatialdata",
                   err=True)  # fmt: skip
        raise typer.Exit(2)
    findings = []
    for target in dict.fromkeys(to):
        findings += run_export(cfg, target).findings
    _finish(findings, cfg.output_dir)


@app.command()
def report(config: Annotated[Path, typer.Argument(help="Configuration file.")]) -> None:
    """Rebuild report.html from the outputs already in the output folder (runs nothing)."""
    from anzu.report.builder import build_report

    cfg = _load(config)
    path = build_report(cfg.output_dir, cfg.project)
    typer.echo(f"Report: {path}")


@app.command()
def run(
    config: Annotated[Path, typer.Argument(help="Configuration file.")],
    force: Annotated[bool, typer.Option("--force", help="Rerun every step.")] = False,
    from_step: Annotated[
        str | None,
        typer.Option("--from", help="Rerun this step and every step after it."),
    ] = None,
) -> None:
    """Run every step in order, skipping steps whose inputs and settings have not changed.

    Steps: inspect, qc-registration, quantify, qc, structures, agreement,
    integrate, proximity, the exports listed in export.formats, and the report.

    Steps that no sample needs are left out: qc-registration, quantify and
    agreement without a protein image, structures and proximity without
    structures. The run stops at the first step with a failed check.
    """
    from anzu.pipeline import run_pipeline

    cfg = _load(config)
    try:
        records, stopped = run_pipeline(cfg, config, force, from_step, echo=typer.echo)
    except ValueError as err:
        typer.echo(f"run: {err}", err=True)
        raise typer.Exit(2) from err
    typer.echo("\nSummary:")
    for r in records:
        seconds = f"{r['seconds']:>8.1f} s" if "seconds" in r else " " * 10
        typer.echo(f"  {r['action']:<14} {r['step']:<20} {seconds}  {r['reason']}")
    typer.echo(f"\nReport: {Path(cfg.output_dir) / 'report.html'}")
    if stopped is not None:
        typer.echo(f"The run stopped at {stopped}; see its messages above and the report.",
                   err=True)  # fmt: skip
        raise typer.Exit(1)


@app.command()
def example(
    folder: Annotated[Path, typer.Argument(help="Folder to write the example into.")] = Path(
        "anzu_example"
    ),
    protein_only: Annotated[
        bool,
        typer.Option(
            "--protein-only",
            help="Sections without transcriptomics: a protein image and the cells as a GeoJSON "
            "file, as exported from QuPath.",
        ),
    ] = False,
) -> None:
    """Write two small synthetic sections and a configuration, to try anzu without data."""
    from anzu.synthetic import write_example  # heavy imports only when a command runs

    if folder.exists() and any(folder.iterdir()):
        typer.echo(f"{folder} exists and is not empty; choose another folder", err=True)
        raise typer.Exit(1)
    config = write_example(folder, protein_only)
    typer.echo(f"Wrote synthetic example data and {config}.\nRun it with:  anzu run {config}")


@app.command()
def overlay(
    config: Annotated[Path, typer.Argument(help="Configuration file.")],
    sample: Annotated[str, typer.Option("--sample", help="Sample ID.")],
    center: Annotated[
        tuple[float, float], typer.Option("--center", help="Region center x y, in µm.")
    ],
    size: Annotated[float, typer.Option("--size", help="Region side, in µm.")] = 150.0,
    channel: Annotated[
        list[str] | None, typer.Option("--channel", help="Protein channel to show (repeatable).")
    ] = None,
    gene: Annotated[
        list[str] | None,
        typer.Option("--gene", help="Gene whose transcripts to show (repeatable)."),
    ] = None,
) -> None:
    """Draw images, outlines and transcripts of one region on top of each other."""
    from anzu.overlay import make_overlay

    cfg = _load(config)
    try:
        path = make_overlay(cfg, sample, center, size, channel, gene)
    except (KeyError, ValueError) as err:
        typer.echo(f"overlay: {err}", err=True)
        raise typer.Exit(1) from err
    typer.echo(f"Wrote {path}")
