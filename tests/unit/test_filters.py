"""Tests of the RNA and protein cell filters."""

import numpy as np
import pandas as pd
import pytest

from anzu.config import ProteinFilterConfig, RnaFilterConfig
from anzu.io.xenium import read_xenium_cells
from anzu.qc.filters import apply_filters, protein_qc, rna_qc


@pytest.fixture(scope="module")
def table(xenium_section):
    """The Xenium cell table of the standard synthetic section."""
    return read_xenium_cells(xenium_section.path).table


def test_rna_values_match_the_truth(table, xenium_section):
    frame = rna_qc(table, RnaFilterConfig())
    truth = xenium_section.counts.reindex(frame.index)[list(table.var_names)]  # genes only
    np.testing.assert_array_equal(frame["rna_counts"], truth.sum(axis=1))
    np.testing.assert_array_equal(frame["rna_genes"], (truth > 0).sum(axis=1))


def test_rna_filters_use_the_configured_thresholds(table):
    base = rna_qc(table, RnaFilterConfig(min_counts=0, min_genes=0))
    min_counts = int(base["rna_counts"].median())
    min_genes = int(base["rna_genes"].median())
    frame = rna_qc(table, RnaFilterConfig(min_counts=min_counts, min_genes=min_genes))
    np.testing.assert_array_equal(frame["pass_rna_counts"], base["rna_counts"] >= min_counts)
    np.testing.assert_array_equal(frame["pass_rna_genes"], base["rna_genes"] >= min_genes)
    assert frame["pass_rna_controls"].all()  # not applied by default


def test_control_fraction_filter(table):
    frame = rna_qc(table, RnaFilterConfig(max_control_fraction=0.0))
    has_controls = frame["control_probe_counts"] + frame["control_codeword_counts"] > 0
    np.testing.assert_array_equal(frame["pass_rna_controls"], ~has_controls)


def make_means(n: int, seed: int, scale: float = 1.0) -> pd.DataFrame:
    """Random per-cell means for three channels, lognormal like intensities."""
    rng = np.random.default_rng(seed)
    values = rng.lognormal(3, 1, (n, 3)) * scale
    return pd.DataFrame(values, columns=["A", "B", "C"],
                        index=pd.Index([f"c{i}" for i in range(n)], name="cell_id"))  # fmt: skip


def test_top_and_bottom_intensity_percent():
    means = make_means(1000, 0)
    settings = ProteinFilterConfig(top_intensity_percent=2, bottom_intensity_percent=1)
    frame = protein_qc(means, ["A", "B", "C"], settings)
    total = means.sum(axis=1)
    expected = (total <= np.percentile(total, 98)) & (total >= np.percentile(total, 1))
    np.testing.assert_array_equal(frame["pass_protein_intensity"], expected)
    assert (~frame["pass_protein_intensity"]).sum() == pytest.approx(30, abs=2)


def test_zero_percent_removes_nothing():
    means = make_means(200, 1)
    frame = protein_qc(means, ["A", "B", "C"], ProteinFilterConfig(top_intensity_percent=0))
    assert frame["pass_protein_intensity"].all()
    assert frame["pass_protein_zscore"].all()  # optional filter off by default


def test_zscore_sum_is_per_protein_and_per_section():
    settings = ProteinFilterConfig(sum_zscore_top_percent=5)
    a = protein_qc(make_means(500, 2), ["A", "B", "C"], settings)
    # The same cells imaged ten times brighter in another section: per-section z-scores are
    # unchanged, so the same cells are removed.
    b = protein_qc(make_means(500, 2, scale=10.0), ["A", "B", "C"], settings)
    np.testing.assert_allclose(a["protein_sum_z"], b["protein_sum_z"])
    np.testing.assert_array_equal(a["pass_protein_zscore"], b["pass_protein_zscore"])
    assert (~a["pass_protein_zscore"]).sum() == 25
    # Per protein, not per cell: the sums are not all zero.
    assert a["protein_sum_z"].abs().max() > 1


def test_unmeasured_cells_fail_only_the_measured_filter():
    means = make_means(300, 3)
    means.iloc[:10] = np.nan  # cells outside the protein image
    frame = protein_qc(means, ["A", "B", "C"], ProteinFilterConfig())
    assert not frame["pass_protein_measured"].iloc[:10].any()
    assert frame["pass_protein_measured"].iloc[10:].all()
    total = means.sum(axis=1, min_count=3).iloc[10:]
    assert (~frame["pass_protein_intensity"].iloc[10:]).sum() == (
        total > np.percentile(total, 99)
    ).sum()


def test_cells_zero_in_every_channel_are_not_measured():
    # Zero in all channels means the cell lies in the zero-filled area outside the scan.
    means = make_means(300, 5)
    means["DAPI"] = 1.0
    means.iloc[:7] = 0.0
    means.iloc[7, :3] = 0.0  # zero in the filter channels but not in DAPI: still measured
    frame = protein_qc(means, ["A", "B", "C"], ProteinFilterConfig())
    assert not frame["pass_protein_measured"].iloc[:7].any()
    assert frame["pass_protein_measured"].iloc[7:].all()


def test_apply_filters_records_what_each_filter_removes(table):
    means = make_means(len(table), 4)
    means.index = pd.Index(table.obs["cell_id"].astype(str).to_numpy(), name="cell_id")
    result = apply_filters("A", table, means, ["A", "B", "C"], RnaFilterConfig(),
                           ProteinFilterConfig(sum_zscore_top_percent=5))  # fmt: skip
    cells = result.cells
    assert (cells["cell_key"] == "A:" + cells["cell_id"]).all()
    filters = [c for c in cells if c.startswith("pass_")]
    np.testing.assert_array_equal(cells["keep"], cells[filters].all(axis=1))
    for c in filters:
        assert result.summary["removed"][c] == int((~cells[c]).sum())
    assert result.summary["n_kept"] == int(cells["keep"].sum())


def test_apply_filters_without_quantification(table):
    result = apply_filters("A", table, None, [], RnaFilterConfig(), ProteinFilterConfig())
    assert "pass_protein_intensity" not in result.cells
    assert any(f.level == "warn" for f in result.findings)
