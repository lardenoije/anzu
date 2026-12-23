"""Build the self-contained HTML report from the results in the output folder.

Each step writes its summary to ``results/<step>.json`` and its figures to ``figures/``.
The report reads whatever is there, so it can be rebuilt at any time and grows as more
steps are run. Figures are embedded in the HTML file (base64), so the report is a single
file that can be shared without its folder.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import yaml
from jinja2 import Environment, PackageLoader, select_autoescape

from anzu.findings import LEVELS
from anzu.outputs import read_json, read_run

#: Report sections in display order: (results file stem, title).
SECTIONS: tuple[tuple[str, str], ...] = (
    ("inputs", "Inputs"),
    ("qc_registration", "Registration"),
    ("qc_ids", "Cell IDs and coordinates"),
    ("quantify", "Protein quantification"),
    ("qc_channels", "Channels"),
    ("qc_filters", "Cell filters"),
    ("structures", "Structures"),
    ("agreement", "RNA and protein agreement"),
    ("integrate", "Clustering"),
    ("proximity", "Proximity to structures"),
    ("export", "Exports"),
)

#: Display names of the steps in run.json.
STEP_TITLES: dict[str, str] = {
    "inspect": "Inputs", "qc-registration": "Registration", "quantify": "Protein quantification",
    "qc": "Quality control", "structures": "Structures", "agreement": "RNA and protein agreement",
    "integrate": "Clustering", "proximity": "Proximity to structures",
    "export-seurat": "Seurat export", "export-spatialdata": "SpatialData export",
    "report": "Report",
}  # fmt: skip


def _embed(png: Path) -> str | None:
    """Encode a PNG file as a data URI for embedding.

    Parameters
    ----------
    png
        PNG file.

    Returns
    -------
    str or None
        ``data:image/png;base64,...``, or None if the file is missing.
    """
    if not png.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(png.read_bytes()).decode("ascii")


def _fmt(value: object, digits: int = 3) -> str:
    """Format a value for a table cell.

    Parameters
    ----------
    value
        Number, list, None or text.
    digits
        Significant digits for floats.

    Returns
    -------
    str
        Display text.
    """
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, list | tuple):
        return (
            " × ".join(_fmt(v) for v in value)
            if all(isinstance(v, int) for v in value)
            else ", ".join(map(str, value))
        )
    return str(value)


def build_report(output_dir: Path, project: str) -> Path:
    """Write ``report.html`` from the results in the output folder.

    Parameters
    ----------
    output_dir
        The run's output folder.
    project
        Project name for the title.

    Returns
    -------
    Path
        The report file.
    """
    output_dir = Path(output_dir)
    run = read_run(output_dir) or {}
    sections = []
    all_findings = []
    not_run: dict[str, list[str]] = {}  # titles of the steps that did not apply, by reason
    for stem, title in SECTIONS:
        result = read_json(output_dir / "results" / f"{stem}.json")
        if result is None:
            continue
        if result.get("not_run"):
            # No sample has the step's modalities: one line in the summary instead of a
            # section without results.
            not_run.setdefault(result["not_run"], []).append(title)
            continue
        figures = [
            {"src": _embed(output_dir / "figures" / f"{name}.png"), "caption": caption}
            for name, caption in result.get("figures", [])
        ]
        findings = sorted(result.get("findings", []), key=lambda f: -LEVELS.index(f["level"]))
        all_findings += [{**f, "section": title, "section_id": stem} for f in findings]
        section = {"id": stem, "title": title, "result": result, "figures": figures,
                   "findings": findings, "kind": stem}  # fmt: skip
        if stem == "qc_filters":
            # Every filter of any sample, for the table's columns: samples without a protein
            # image have no protein filters.
            names: list[str] = []
            for summary in result.get("summaries", {}).values():
                names += [n for n in summary.get("removed", {}) if n not in names]
            section["filter_names"] = names
        sections.append(section)

    # What the samples have, so the tables and texts leave out what the run is not about.
    inputs = (read_json(output_dir / "results" / "inputs.json") or {}).get("samples", [])
    has = {"rna": any(x.get("xenium") for x in inputs),
           "protein": any(x.get("protein") for x in inputs)}  # fmt: skip

    env = Environment(
        loader=PackageLoader("anzu", "report/templates"),
        autoescape=select_autoescape(["html", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["fmt"] = _fmt
    counts = {level: sum(f["level"] == level for f in all_findings) for level in LEVELS}
    # Run summary: warnings and failures of every section in one list, most severe first,
    # and the configuration as YAML (as the user would write it, with defaults filled in).
    attention = sorted((f for f in all_findings if f["level"] in ("warn", "fail")),
                       key=lambda f: -LEVELS.index(f["level"]))  # fmt: skip
    config_yaml = (
        yaml.safe_dump(run["config"], sort_keys=False, allow_unicode=True)
        if run.get("config") else None
    )  # fmt: skip
    html = env.get_template("report.html.j2").render(
        project=project,
        created=datetime.now().strftime("%d/%m/%Y %H:%M"),
        run=run,
        sections=sections,
        not_run=not_run,
        has=has,
        counts=counts,
        attention=attention,
        config_yaml=config_yaml,
        step_titles=STEP_TITLES,
    )
    path = output_dir / "report.html"
    path.write_text(html, encoding="utf-8")
    return path
