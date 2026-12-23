"""The proximity step on synthetic sections.

Two copies of one synthetic section are two sections of the same donor, each with two
painted plaques. Transcripts of one gene are added in a thin ring around every plaque, so
that gene must come out as the one most raised next to the plaques; the other genes are
spread by the cells, with no link to the plaques. A third section without structures takes
no part.
"""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, mapping
from tests.conftest import write_config
from tests.integration.test_structures_step import DISKS_UM, SMALL, STRIP_X_UM
from typer.testing import CliRunner

from anzu import synthetic
from anzu.cli import app
from anzu.io.xenium import read_gene_names

runner = CliRunner()


def _with_ring_gene(source, target, gene, n=4000, width_um=6.0, seed=0):
    """Copy a Xenium folder and add transcripts of ``gene`` in a ring around each plaque."""
    shutil.copytree(source, target)
    file = target / "transcripts.parquet"
    table = pd.read_parquet(file)
    rng = np.random.default_rng(seed)
    rows = []
    for x, y, r in DISKS_UM:
        angle = rng.uniform(0, 2 * np.pi, n)
        # Just outside the painted disk: the segmented plaque comes out a little wider, so
        # some land inside it; all are within about width_um of its edge.
        radius = r + rng.uniform(1.0, width_um, n)
        rows.append(pd.DataFrame({"x_location": x + radius * np.cos(angle),
                                  "y_location": y + radius * np.sin(angle)}))  # fmt: skip
    extra = pd.concat(rows, ignore_index=True)
    template = table.iloc[np.zeros(len(extra), int)].reset_index(drop=True)
    template["x_location"] = extra["x_location"].to_numpy(np.float32)
    template["y_location"] = extra["y_location"].to_numpy(np.float32)
    template["feature_name"] = gene
    template["qv"] = np.float32(40.0)
    template["cell_id"] = "UNASSIGNED"
    template["transcript_id"] = table["transcript_id"].max() + 1 + np.arange(len(extra))
    for column in table.columns:
        template[column] = template[column].astype(table[column].dtype)
    pd.concat([table, template], ignore_index=True).to_parquet(file, index=False)
    return target


@pytest.fixture(scope="module")
def sections(tmp_path_factory, large_section):
    folder = tmp_path_factory.mktemp("proximity")
    gene = read_gene_names(large_section.path)[3]
    a = _with_ring_gene(large_section.path, folder / "A", gene, seed=1)
    b = _with_ring_gene(large_section.path, folder / "B", gene, seed=2)
    image = synthetic.write_structure_image(large_section, folder / "abeta.ome.tif",
                                            unstained_from_x_um=STRIP_X_UM,
                                            disks_um=DISKS_UM)  # fmt: skip
    return a, b, image.path, gene


def test_proximity_step(tmp_path, sections, xenium_section):
    a, b, image, gene = sections
    plaques = [{"name": "plaques", "image": str(image), "channel": "Abeta"}]
    entries = [
        {"id": "A", "donor": "D1", "transcriptomics": {"path": str(a)}, "structures": plaques},
        {"id": "B", "donor": "D1", "transcriptomics": {"path": str(b)}, "structures": plaques},
        {"id": "C", "transcriptomics": {"path": str(xenium_section.path)}},
    ]  # fmt: skip
    # Small sections: fewer expected counts under the kernel are enough for a curve.
    config = write_config(tmp_path / "anzu.yaml", entries, **SMALL,
                          proximity={"min_expected": 5, "top_genes": 3})  # fmt: skip
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    steps = {r["step"]: r for r in json.loads((out / "run.json").read_text())["last_run"]["steps"]}
    assert steps["proximity"]["action"] == "ran"

    summary = pd.read_csv(out / "tables" / "proximity_summary.csv")
    curves = pd.read_parquet(out / "tables" / "proximity_curves.parquet")
    # Two sections of one donor: rows per sample, the donor and all donors; C takes no part.
    tx = summary[summary["group"] == "transcripts"]
    assert set(tx["unit"]) == {"A", "B", "D1", "all"}
    assert set(curves["level"]) == {"sample", "donor", "all donors"}
    # The ring gene is the one most raised at the edge, at every level.
    for unit, rows in tx.groupby("unit"):
        top = rows.sort_values("log2_share_edge", ascending=False).iloc[0]
        assert top["feature"] == gene, unit
        assert top["log2_share_edge"] > 0.5  # 1.4 times its share over the region
    # The donor is the sum of its two sections: its count is theirs together.
    count = tx.set_index(["unit", "feature"])["count"]
    assert count[("D1", gene)] == count[("A", gene)] + count[("B", gene)]
    # Clusters of the RNA clustering are counted too, with a curve for all cells.
    assert "rna:leiden" in set(summary["group"])
    everyone = summary[(summary["level"] == "all donors") & (summary["group"] == "rna:leiden")]
    assert everyone["count"].sum() > 0

    report = (out / "report.html").read_text()
    assert "Proximity to structures" in report and "proximity_curves.parquet" in report
    figures = json.loads((out / "results" / "proximity.json").read_text())["figures"]
    names = [name for name, _ in figures]
    assert "proximity_plaques_genes_heatmap" in names and "proximity_plaques_genes" in names
    assert "proximity_plaques_clusters_rna_leiden" in names
    for name in names:
        assert (out / "figures" / f"{name}.png").is_file()
    findings = json.loads((out / "results" / "proximity.json").read_text())["findings"]
    assert any("2 samples of 1 donors" in f["message"] for f in findings)


def _outlines(path, class_name, discs):
    """Write circles (x, y, radius in µm) of one QuPath class as a bare list of features."""
    features = [{"type": "Feature", "geometry": mapping(Point(x, y).buffer(r)),
                 "properties": {"classification": {"name": class_name}}}
                for x, y, r in discs]  # fmt: skip
    path.write_text(json.dumps(features))
    return str(path)


def test_outlines_with_their_own_class_and_a_sample_without_structures(tmp_path, sections):
    """Outlines of a foreign class are used; a sample whose outlines were all deleted runs."""
    a, b, _, gene = sections
    drawn = _outlines(tmp_path / "drawn.geojson", "Amyloid plaque", DISKS_UM)
    deleted = _outlines(tmp_path / "deleted.geojson", "stained region", [(100, 100, 90)])
    entries = [
        {"id": "A", "transcriptomics": {"path": str(a)},
         "structures": [{"name": "plaques", "polygons": drawn}]},
        {"id": "B", "transcriptomics": {"path": str(b)},
         "structures": [{"name": "plaques", "polygons": deleted}]},
    ]  # fmt: skip
    config = write_config(tmp_path / "anzu.yaml", entries, **SMALL,
                          proximity={"min_expected": 5, "top_genes": 3})  # fmt: skip
    result = runner.invoke(app, ["inspect", str(config)])
    assert "class 'Amyloid plaque', the file's only class" in result.output
    assert "the file holds no outlines of this structure" in result.output
    _outlines(tmp_path / "drawn.geojson", "Amyloid plaque", DISKS_UM[:1])
    result = runner.invoke(app, ["inspect", str(config)])
    assert "1 outline of class" in result.output and "class, is used" in result.output
    _outlines(tmp_path / "drawn.geojson", "Amyloid plaque", DISKS_UM)
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    objects = pd.read_parquet(out / "tables" / "structures.parquet")
    assert objects.groupby("sample_id").size().to_dict() == {"A": len(DISKS_UM)}
    summary = pd.read_csv(out / "tables" / "proximity_summary.csv")
    tx = summary[summary["group"] == "transcripts"]
    # B has no structure to measure from, so the result over donors is A's alone.
    assert set(tx["unit"]) == {"A", "all"}
    assert tx[tx["unit"] == "A"].set_index("feature")["log2_share_edge"].idxmax() == gene


def _without_gene_near_disks(source, target, gene, n=4000, gap_um=40.0, seed=0):
    """Copy a Xenium folder and move ``gene`` away from the plaques.

    Its transcripts within ``gap_um`` of a painted disk are dropped (the kernel reaches 20 µm
    from the edge), and ``n`` are added elsewhere, so that some are expected near the disks.
    """
    _with_ring_gene(source, target, gene, n=n // len(DISKS_UM), seed=seed)
    file = target / "transcripts.parquet"
    table = pd.read_parquet(file)
    original = pd.read_parquet(source / "transcripts.parquet")
    rng = np.random.default_rng(seed)
    added = np.arange(len(original), len(table))
    for column in ("x_location", "y_location"):
        values = table[column].to_numpy().copy()
        values[added] = rng.uniform(original[column].min(), original[column].max(), len(added))
        table[column] = values
    near = np.zeros(len(table), bool)
    for x, y, r in DISKS_UM:
        near |= np.hypot(table["x_location"] - x, table["y_location"] - y) < r + gap_um
    table[~(near & (table["feature_name"] == gene))].to_parquet(file, index=False)
    return target


def test_a_donor_without_a_gene_near_the_structures_is_reported(tmp_path, sections):
    """The zero donor is counted, explained in the table, printed and in the report."""
    a, _, _, gene = sections
    zero = _without_gene_near_disks(a, tmp_path / "Z", gene)
    drawn = _outlines(tmp_path / "drawn.geojson", "plaques", DISKS_UM)
    entries = [{"id": sample, "transcriptomics": {"path": str(path)},
                "structures": [{"name": "plaques", "polygons": drawn}]}
               for sample, path in (("A", a), ("Z", zero))]  # fmt: skip
    config = write_config(tmp_path / "anzu.yaml", entries, **SMALL,
                          proximity={"min_expected": 5, "top_genes": 3})  # fmt: skip
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["proximity", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    summary = pd.read_csv(out / "tables" / "proximity_summary.csv")
    assert summary.columns[-1] == "note"
    row = summary[(summary["unit"] == "all") & (summary["feature"] == gene)].iloc[0]
    assert (row["n_units"], row["n_zero_edge"], row["n_lower"], row["n_higher"]) == (2, 1, 1, 1)
    assert (row["n_units_inside"], row["n_zero_inside"]) == (2, 1)
    assert np.isnan(row["log2_share_edge"]) and np.isnan(row["log2_share_inside"])
    assert "zero transcripts of this gene in 1 of 2 donors with enough tissue (Z)" in row["note"]
    # One message for all genes of this structure name, printed and in the report.
    findings = json.loads((out / "results" / "proximity.json").read_text())["findings"]
    (message,) = [f for f in findings if "depletion, not missing data" in f["message"]]
    assert message["level"] == "info" and "plaques, transcripts: " in message["message"]
    assert "See the column note in" in message["message"]
    assert message["message"] in result.output
    assert message["message"] in (out / "report.html").read_text()
