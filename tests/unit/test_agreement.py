"""Tests of the RNA–protein agreement measures and the marker gene readers."""

import numpy as np
import pandas as pd
import pytest

from anzu.agreement import (
    SampleData,
    agreement_table,
    bootstrap_fold,
    fold_enrichment,
    label_enrichment,
    pair_row,
    percentiles,
    top_membership,
)
from anzu.config import AgreementConfig, LabelMarker, MarkerPair
from anzu.io.xenium import read_gene_counts, read_split_counts, read_xenium_cells

# ---- Measures ----------------------------------------------------------------------------


def test_percentiles_share_ties():
    pct = percentiles(np.array([1.0, 2.0, 2.0, 5.0]))
    assert pct[1] == pct[2]
    assert pct[0] < pct[1] < pct[3]
    assert pct.mean() == pytest.approx(50)


def test_top_membership_shares_ties_fractionally():
    weights = top_membership(np.array([5.0, 3.0, 3.0, 3.0, 1.0]), 2)
    np.testing.assert_allclose(weights, [1, 1 / 3, 1 / 3, 1 / 3, 0])
    assert top_membership(np.zeros(10), 4).sum() == pytest.approx(4)


def test_fold_enrichment_on_a_constructed_case():
    # 1,000 cells, 100 RNA-positive; the 100 top-protein cells include 50 of them.
    rna = np.zeros(1000, bool)
    rna[:100] = True
    protein = np.zeros(1000)
    protein[:50] = 10  # half of the RNA-positive cells are top-protein
    protein[500:550] = 10  # and 50 RNA-negative cells
    observed, expected, fold = fold_enrichment(rna, protein)
    assert observed == pytest.approx(50)
    assert expected == pytest.approx(10)
    assert fold == pytest.approx(5)


def test_ties_give_the_average_over_random_tie_breaking():
    rng = np.random.default_rng(0)
    rna = rng.random(2000) < 0.2
    protein = np.where(rng.random(2000) < 0.1, rng.integers(1, 4, 2000), 0).astype(float)
    protein[rna & (rng.random(2000) < 0.3)] += 1  # some agreement
    exact = fold_enrichment(rna, protein)[2]
    k = rna.sum()
    folds = []
    for _ in range(3000):
        order = np.lexsort((rng.random(len(protein)), -protein))
        top = np.zeros(len(protein), bool)
        top[order[:k]] = True
        folds.append((top & rna).sum() / (k * k / len(protein)))
    assert exact == pytest.approx(np.mean(folds), rel=0.01)


def test_shuffled_data_gives_no_enrichment():
    rng = np.random.default_rng(1)
    rna = rng.random(20_000) < 0.1
    protein = rng.lognormal(0, 1, 20_000)
    fold = fold_enrichment(rna, protein)[2]
    low, high = bootstrap_fold(rna, protein, 200, 0.95, rng)
    assert fold == pytest.approx(1, abs=0.1)
    assert low < 1 < high


def test_known_enrichment_is_recovered_within_the_interval():
    def simulate(n, rng):
        rna = rng.random(n) < 0.1
        protein = rng.normal(0, 1, n) + 1.0 * rna
        return rna, protein

    rng = np.random.default_rng(2)
    truth = fold_enrichment(*simulate(2_000_000, rng))[2]  # the population value
    rna, protein = simulate(20_000, rng)
    low, high = bootstrap_fold(rna, protein, 300, 0.95, rng)
    assert truth > 2  # a clear enrichment
    assert low < truth < high


def test_pair_row_bins_and_correlations():
    rng = np.random.default_rng(3)
    counts = rng.poisson(0.5, 5000).astype(float)
    protein = counts + rng.normal(0, 1, 5000)
    row = pair_row(counts, np.full(5000, 100.0), protein, AgreementConfig(n_bootstrap=20), rng)
    assert row["n_rna_positive"] == int((counts >= 1).sum())
    assert row["median_percentile_0"] < row["median_percentile_1"] < row["median_percentile_3+"]
    assert row["spearman_counts"] > 0.3
    assert row["fold_enrichment"] > 1.5 and row["fold_ci_low"] < row["fold_enrichment"]
    assert row["fold_maximum"] == pytest.approx(5000 / row["n_rna_positive"])


def test_too_few_rna_positive_cells_gives_no_enrichment():
    counts = np.zeros(1000)
    counts[:5] = 1
    row = pair_row(
        counts, np.ones(1000), np.arange(1000.0), AgreementConfig(), np.random.default_rng()
    )
    assert np.isnan(row["fold_enrichment"])


# ---- Tables over samples -----------------------------------------------------------------


def make_sample(sample_id: str, scale: float, seed: int, n: int = 3000) -> SampleData:
    """A sample with one gene (G) whose protein (P) follows it, in every compartment."""
    rng = np.random.default_rng(seed)
    counts = pd.DataFrame({"G": rng.poisson(0.4, n)}, index=[f"c{i}" for i in range(n)])
    nuclear = (counts * 0).add(rng.binomial(counts["G"], 0.3), axis=0)
    cytoplasmic = counts - nuclear
    protein = {
        comp: pd.DataFrame({"P": (counts["G"] + rng.normal(0, 1, n)) * scale}, index=counts.index)
        for comp in ("cell", "nucleus", "cytoplasm")
    }
    library = pd.Series(100.0, index=counts.index)
    return SampleData(sample_id, counts, nuclear, cytoplasmic, library, protein, {"P": "fine"})


def test_agreement_table_rows_and_pooling():
    settings = AgreementConfig(n_bootstrap=10)
    pair = [MarkerPair(gene="G", protein="P")]
    table, findings = agreement_table([make_sample("A", 1, 1), make_sample("B", 1, 2)], pair,
                                      settings)  # fmt: skip
    assert len(table) == 3 * 5  # A, B and pooled; five compartment combinations each
    assert set(table["sample_id"]) == {"A", "B", "pooled"}
    assert (table.loc[table["sample_id"] == "A", "protein_flags"] == "fine").all()
    assert any("times the overlap" in f.message for f in findings)


def test_pooling_uses_percentiles_within_each_sample():
    settings = AgreementConfig(n_bootstrap=0)
    pair = [MarkerPair(gene="G", protein="P")]
    same, _ = agreement_table([make_sample("A", 1, 1), make_sample("B", 1, 2)], pair, settings)
    # Sample B ten times brighter: pooled results are unchanged.
    bright, _ = agreement_table([make_sample("A", 1, 1), make_sample("B", 10, 2)], pair, settings)
    pooled = lambda t: t[t["sample_id"] == "pooled"]["fold_enrichment"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(pooled(same), pooled(bright))


def test_label_enrichment():
    rng = np.random.default_rng(4)
    n = 4000
    protein = pd.DataFrame({"P": rng.normal(0, 1, n)}, index=[f"c{i}" for i in range(n)])
    labels = pd.Series("other", index=protein.index)
    labels[protein["P"] > np.quantile(protein["P"], 0.9)] = "typeX"  # top 10% are typeX
    markers = [LabelMarker(label="typeX", protein="P")]
    table = label_enrichment(labels, protein, markers, AgreementConfig(n_bootstrap=20), "A")
    row = table.iloc[0]
    assert row["n_labeled"] == 400
    assert row["fold_enrichment"] == pytest.approx(10, rel=0.01)  # 1 / 0.1


# ---- Readers -----------------------------------------------------------------------------


def test_read_gene_counts_matches_the_cell_table(xenium_section):
    genes = ["PTPRC", "CD68", "NOT_A_GENE"]
    counts = read_gene_counts(xenium_section.path, genes)
    assert list(counts.columns) == ["PTPRC", "CD68"]
    table = read_xenium_cells(xenium_section.path, nuclei=False).table
    expected = table[:, ["PTPRC", "CD68"]].to_df()
    expected.index = table.obs["cell_id"].astype(str).to_numpy()
    np.testing.assert_array_equal(counts.reindex(expected.index).to_numpy(), expected.to_numpy())


def test_nuclear_and_cytoplasmic_counts_add_up_to_the_whole_cell(xenium_section):
    genes = ["PTPRC", "CD68", "EPCAM"]
    whole = read_gene_counts(xenium_section.path, genes)
    nuclear, cytoplasmic = read_split_counts(xenium_section.path, genes)
    total = nuclear.add(cytoplasmic, fill_value=0).reindex(whole.index, fill_value=0)
    np.testing.assert_array_equal(total.to_numpy(), whole.to_numpy())
    assert nuclear.to_numpy().sum() > 0 and cytoplasmic.to_numpy().sum() > 0


def test_a_protein_missing_from_one_panel_is_skipped_there():
    other_panel = make_sample("B", 1, 2)
    for comp in other_panel.protein:
        other_panel.protein[comp]["P"] = np.nan  # B's panel has no P (column all missing)
    table, findings = agreement_table([make_sample("A", 1, 1), other_panel],
                                      [MarkerPair(gene="G", protein="P")],
                                      AgreementConfig(n_bootstrap=0))  # fmt: skip
    assert set(table["sample_id"]) == {"A"}
    assert any(f.sample == "B" and "not measured" in f.message for f in findings)
    labels = pd.Series("x", index=other_panel.counts.index)
    markers = [LabelMarker(label="x", protein="P")]
    assert label_enrichment(labels, other_panel.protein["cell"], markers, AgreementConfig(),
                            "B").empty  # fmt: skip
