"""End-to-end run of `anzu agreement` on synthetic data."""

import json

import pandas as pd
from tests.conftest import sample_entry, write_config
from typer.testing import CliRunner

from anzu.cli import app

runner = CliRunner()

PAIRS = [{"gene": "PTPRC", "protein": "CD45"}, {"gene": "EPCAM", "protein": "PanCK"}]


def test_agreement(tmp_path, xenium_section, protein_image, second_section, second_protein_image):
    # External labels for sample A: the synthetic cell types.
    labels = tmp_path / "labels_A.csv"
    layout = xenium_section.layout
    pd.DataFrame({"cell_id": layout.cell_ids, "label": layout.cell_types}).to_csv(
        labels, index=False
    )
    entry_a = sample_entry("A", xenium_section, protein_image)
    entry_a["labels"] = str(labels)
    config = write_config(
        tmp_path / "anzu.yaml",
        [entry_a, sample_entry("B", second_section, second_protein_image)],
        quantify={"n_workers": 1},
        qc={"channels": {"overview_um": 0.25, "n_sample_tiles": 5}},
        marker_pairs=PAIRS,
        agreement={"n_bootstrap": 20, "min_rna_positive": 5,
                   "label_markers": [{"label": "epithelial", "protein": "PanCK"}]},
    )  # fmt: skip
    for step in ("quantify", "qc", "agreement"):
        result = runner.invoke(app, [step, str(config)])
        assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    table = pd.read_csv(out / "tables" / "agreement.csv")
    assert set(table["sample_id"]) == {"A", "B", "pooled"}
    whole = table[(table["protein_compartment"] == "cell") & (table["rna_compartment"] == "cell")]
    # The synthetic immune cells carry both PTPRC transcripts and CD45 protein.
    assert (whole.loc[whole["gene"] == "PTPRC", "fold_enrichment"] > 1).all()
    for name in ("agreement_fold", "agreement_percentiles"):
        assert (out / "figures" / f"{name}.png").is_file()
    label_table = pd.read_csv(out / "tables" / "agreement_labels.csv")
    assert list(label_table["sample_id"]) == ["A"]  # only sample A has labels
    assert label_table.loc[0, "fold_enrichment"] > 2  # epithelial cells carry PanCK
    results = json.loads((out / "results" / "agreement.json").read_text())
    assert len(results["rows"]) == len(whole)
    assert "RNA and protein agreement" in (out / "report.html").read_text()


def test_agreement_needs_qc_first(tmp_path, xenium_section, protein_image):
    config = write_config(
        tmp_path / "anzu.yaml",
        [sample_entry("A", xenium_section, protein_image)],
        marker_pairs=PAIRS,
    )
    result = runner.invoke(app, ["agreement", str(config)])
    assert result.exit_code == 1
    assert "run anzu" in result.output
