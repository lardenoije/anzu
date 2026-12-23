"""Agreement between RNA and protein for markers measured in both modalities.

For each configured pair (for example the gene PTPRC and the protein CD45), anzu asks whether
cells with the transcript also show the protein. Xenium detects a small fraction of each
cell's transcripts, so most cells have zero counts even when they express the gene. That
caps every correlation between the two modalities; the measures below are chosen to be
informative despite that.

Per pair, sample and protein compartment (cell, nucleus, cytoplasm), on the cells that pass
the QC filters:

- **Protein percentile by transcript count.** Protein values are turned into percentiles
  within the sample (0 to 100; tied values share their average rank). Cells are grouped by
  their transcript count (0, 1, 2, 3 or more), and the median percentile per group is
  reported. With agreement, the percentile rises with the count.
- **Spearman correlation** between protein and transcript counts, and between protein and
  library-size-normalized counts (counts per 100 gene counts in the cell).
- **Rank-matched overlap.** Take as many top-protein cells as there are RNA-positive cells
  (at least one transcript), count how many cells are in both groups, and divide by the
  number expected by chance (``k * k / n`` for ``k`` RNA-positive cells out of ``n``). A
  fold enrichment of 1 means no agreement. Where the protein cutoff falls inside a group of
  tied values (common in 8-bit images, where many cells are exactly 0), each tied cell
  counts as a fraction of a top cell, which equals the average over every way of breaking
  the tie. A bootstrap over cells gives a confidence interval.

RNA can also be split into transcripts inside and outside the nucleus outline (Xenium's
``overlaps_nucleus``). Matched rows compare nuclear RNA with the nucleus protein value, and
cytoplasmic RNA with the cytoplasm value. Fewer cells are RNA-positive within one
compartment than in the whole cell, and the largest possible fold enrichment (all
RNA-positive cells among the top-protein cells, ``n / k``) rises as ``k`` falls. Folds are
therefore compared between protein compartments for the same RNA counts; a matched row's
higher fold does not by itself show better agreement. The table reports ``fold_maximum``.

Sections are also pooled: percentiles are computed within each section first, so pooling
does not mix intensity scales.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from anzu.config import AgreementConfig, LabelMarker, MarkerPair
from anzu.findings import Finding

#: Transcript count bins for the percentile summary: 0, 1, 2, and 3 or more.
COUNT_BINS: tuple[str, ...] = ("0", "1", "2", "3+")

#: Columns of ``tables/agreement.csv``.
AGREEMENT_COLUMNS: tuple[str, ...] = (
    "sample_id", "gene", "protein", "protein_compartment", "rna_compartment", "n_cells",
    "n_rna_positive", "fraction_rna_positive", "spearman_counts", "spearman_normalized",
    "overlap_observed", "overlap_expected", "fold_enrichment", "fold_ci_low", "fold_ci_high",
    "fold_maximum", *(f"median_percentile_{b}" for b in COUNT_BINS), "protein_flags",
)  # fmt: skip


def percentiles(values: np.ndarray) -> np.ndarray:
    """Turn values into percentiles (0 to 100), with tied values sharing their average rank.

    Parameters
    ----------
    values
        Values of the cells of one sample.

    Returns
    -------
    numpy.ndarray
        Percentile of each value.
    """
    if len(values) == 0:
        return np.zeros(0)
    return 100.0 * (rankdata(values, method="average") - 0.5) / len(values)


def top_membership(values: np.ndarray, k: int) -> np.ndarray:
    """Membership of each cell in the top ``k`` by value, sharing ties fractionally.

    Cells above the cutoff value count fully; cells at the cutoff value share the remaining
    places equally, which equals the average over all ways of breaking the tie.

    Parameters
    ----------
    values
        Values of the cells.
    k
        Number of top cells wanted.

    Returns
    -------
    numpy.ndarray
        Weights between 0 and 1 that sum to ``k``.
    """
    n = len(values)
    k = int(min(max(k, 0), n))
    weights = np.zeros(n)
    if k == 0:
        return weights
    cutoff = np.partition(values, n - k)[n - k]  # the k-th largest value
    above = values > cutoff
    tied = values == cutoff
    weights[above] = 1.0
    weights[tied] = (k - above.sum()) / tied.sum()
    return weights


def fold_enrichment(rna_positive: np.ndarray, protein: np.ndarray) -> tuple[float, float, float]:
    """Rank-matched overlap between RNA-positive cells and top-protein cells.

    Parameters
    ----------
    rna_positive
        True for cells with at least one transcript.
    protein
        Protein values of the same cells.

    Returns
    -------
    tuple of float
        Observed overlap, overlap expected by chance, and their ratio (NaN without
        RNA-positive cells).
    """
    n = len(protein)
    k = int(rna_positive.sum())
    if n == 0 or k == 0:
        return 0.0, 0.0, float("nan")
    observed = float(top_membership(protein, k)[rna_positive].sum())
    expected = k * k / n
    return observed, expected, observed / expected


def bootstrap_fold(
    rna_positive: np.ndarray,
    protein: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Bootstrap confidence interval of the fold enrichment (cells resampled with replacement).

    Parameters
    ----------
    rna_positive
        True for RNA-positive cells.
    protein
        Protein values.
    n_bootstrap
        Number of resamples (0 for no interval).
    confidence
        Confidence level, for example 0.95.
    rng
        Random number generator.

    Returns
    -------
    tuple of float
        Lower and upper bound (percentile interval), NaN without resamples.
    """
    if n_bootstrap == 0 or len(protein) == 0:
        return float("nan"), float("nan")
    n = len(protein)
    folds = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        pick = rng.integers(0, n, n)
        folds[b] = fold_enrichment(rna_positive[pick], protein[pick])[2]
    alpha = (1 - confidence) / 2
    low, high = np.nanquantile(folds, [alpha, 1 - alpha])
    return float(low), float(high)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation, NaN when either side is constant.

    Parameters
    ----------
    a, b
        Values.

    Returns
    -------
    float
        Correlation.
    """
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def _measured(table: pd.DataFrame, channel: str) -> bool:
    """Check that a channel has values in this sample (it may be another panel's channel).

    Parameters
    ----------
    table
        Protein values of one sample, one column per channel.
    channel
        Channel name.

    Returns
    -------
    bool
        Whether the column exists and has at least one value.
    """
    return channel in table and bool(table[channel].notna().any())


def pair_row(
    counts: np.ndarray,
    library_size: np.ndarray,
    protein: np.ndarray,
    settings: AgreementConfig,
    rng: np.random.Generator,
) -> dict:
    """Every agreement measure for one pair, sample and compartment.

    Parameters
    ----------
    counts
        Transcript counts per cell.
    library_size
        Gene counts per cell (for the normalized correlation).
    protein
        Protein values per cell, or within-sample percentiles (the ranks are the same).
    settings
        Agreement settings.
    rng
        Random number generator for the bootstrap.

    Returns
    -------
    dict
        Values for the agreement table (without identification columns).
    """
    ok = np.isfinite(protein) & np.isfinite(counts)
    counts, library_size, protein = counts[ok], library_size[ok], protein[ok]
    pct = percentiles(protein)
    positive = counts >= 1
    n_pos = int(positive.sum())
    row: dict = {
        "n_cells": len(counts),
        "n_rna_positive": n_pos,
        "fraction_rna_positive": n_pos / len(counts) if len(counts) else float("nan"),
        "spearman_counts": _spearman(counts, protein),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        normalized = np.where(library_size > 0, counts / library_size * 100, 0.0)
    row["spearman_normalized"] = _spearman(normalized, protein)
    bins = np.minimum(counts, 3).astype(int)
    for b, name in enumerate(COUNT_BINS):
        group = pct[bins == b]
        row[f"median_percentile_{name}"] = float(np.median(group)) if len(group) else np.nan
    if n_pos >= settings.min_rna_positive:
        observed, expected, fold = fold_enrichment(positive, protein)
        low, high = bootstrap_fold(positive, pct, settings.n_bootstrap, settings.confidence, rng)
    else:
        observed = expected = fold = low = high = float("nan")
    row.update(overlap_observed=observed, overlap_expected=expected, fold_enrichment=fold,
               fold_ci_low=low, fold_ci_high=high)  # fmt: skip
    # The largest fold possible: every RNA-positive cell among the top-protein cells. It
    # rises as RNA-positive cells get rarer, so folds are only comparable at similar values.
    row["fold_maximum"] = len(counts) / n_pos if n_pos else float("nan")
    return row


@dataclass
class SampleData:
    """What the agreement needs from one sample, for the cells that pass the filters.

    Parameters
    ----------
    sample_id
        Sample ID.
    counts
        Whole-cell transcript counts: cells by marker genes.
    nuclear, cytoplasmic
        The same counts split by Xenium's nucleus overlap (None if not available).
    library_size
        Gene counts per cell (aligned with ``counts``).
    protein
        Per compartment: cells by protein channels, aligned with ``counts``.
    flags
        Channel flags from the channel checks, per channel (may be empty).
    """

    sample_id: str
    counts: pd.DataFrame
    nuclear: pd.DataFrame | None
    cytoplasmic: pd.DataFrame | None
    library_size: pd.Series
    protein: dict[str, pd.DataFrame]
    flags: dict[str, str] = field(default_factory=dict)


#: Rows per pair: (protein compartment, RNA compartment).
COMBINATIONS: tuple[tuple[str, str], ...] = (
    ("cell", "cell"), ("nucleus", "cell"), ("cytoplasm", "cell"),
    ("nucleus", "nucleus"), ("cytoplasm", "cytoplasm"),
)  # fmt: skip


def agreement_table(
    samples: list[SampleData], pairs: list[MarkerPair], settings: AgreementConfig
) -> tuple[pd.DataFrame, list[Finding]]:
    """Agreement rows for every pair, sample (and all samples pooled) and compartment.

    Parameters
    ----------
    samples
        Data per sample.
    pairs
        Marker pairs.
    settings
        Agreement settings.

    Returns
    -------
    tuple
        The agreement table (``AGREEMENT_COLUMNS``) and findings.
    """
    rng = np.random.default_rng(settings.seed)
    rows = []
    findings: list[Finding] = []
    for pair in pairs:
        pooled: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for s in samples:
            if pair.gene not in s.counts or not _measured(s.protein["cell"], pair.protein):
                findings.append(
                    Finding(
                        "warn",
                        "agreement",
                        f"{pair.gene}/{pair.protein}: gene or protein not measured; skipped",
                        s.sample_id,
                    )
                )
                continue
            rna = {"cell": s.counts, "nucleus": s.nuclear, "cytoplasm": s.cytoplasmic}
            cell: dict = {}
            for p_comp, r_comp in COMBINATIONS:
                if rna[r_comp] is None:
                    continue
                counts = rna[r_comp][pair.gene].to_numpy(float)
                protein = s.protein[p_comp][pair.protein].to_numpy(float)
                library = s.library_size.to_numpy(float)
                row = pair_row(counts, library, protein, settings, rng)
                row.update(sample_id=s.sample_id, gene=pair.gene, protein=pair.protein,
                           protein_compartment=p_comp, rna_compartment=r_comp,
                           protein_flags=s.flags.get(pair.protein, ""))  # fmt: skip
                rows.append(row)
                if (p_comp, r_comp) == ("cell", "cell"):
                    cell = row
                # Percentiles within the sample, so pooled samples share one scale.
                ok = np.isfinite(protein)
                pct = np.full(len(protein), np.nan)
                pct[ok] = percentiles(protein[ok])
                pooled.setdefault((p_comp, r_comp), []).append((counts, library, pct))
            if np.isfinite(cell["fold_enrichment"]):
                findings.append(Finding("info", "agreement",
                    f"{pair.gene}/{pair.protein}: {cell['fold_enrichment']:.2f} times the "
                    f"overlap expected by chance (whole cell; {cell['n_rna_positive']:,} "
                    "RNA-positive cells)", s.sample_id))  # fmt: skip
            else:
                findings.append(Finding("warn", "agreement",
                    f"{pair.gene}/{pair.protein}: only {cell['n_rna_positive']} RNA-positive "
                    f"cells (at least {settings.min_rna_positive} needed); no enrichment",
                    s.sample_id))  # fmt: skip
        if len(samples) > 1:
            for (p_comp, r_comp), parts in pooled.items():
                if len(parts) < 2:
                    continue
                counts, library, pct = (np.concatenate(x) for x in zip(*parts, strict=True))
                row = pair_row(counts, library, pct, settings, rng)
                row.update(sample_id="pooled", gene=pair.gene, protein=pair.protein,
                           protein_compartment=p_comp, rna_compartment=r_comp,
                           protein_flags="")  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows).reindex(columns=AGREEMENT_COLUMNS), findings


def label_enrichment(
    labels: pd.Series,
    protein: pd.DataFrame,
    label_markers: list[LabelMarker],
    settings: AgreementConfig,
    sample_id: str,
) -> pd.DataFrame:
    """Enrichment of cells with a cell type label among the top cells for its marker protein.

    Parameters
    ----------
    labels
        Label per cell (index ``cell_id``), for the cells that pass the filters.
    protein
        Whole-cell protein values, same cells.
    label_markers
        Labels and the protein channel that marks each.
    settings
        Agreement settings.
    sample_id
        Sample ID.

    Returns
    -------
    pandas.DataFrame
        One row per label: ``sample_id``, ``label``, ``protein``, ``n_cells``,
        ``n_labeled``, ``overlap_observed``, ``overlap_expected``, ``fold_enrichment`` and
        the bootstrap interval.
    """
    rng = np.random.default_rng(settings.seed)
    labels = labels.reindex(protein.index)
    rows = []
    for marker in label_markers:
        label, channel = marker.label, marker.protein
        if not _measured(protein, channel):
            continue  # not in this sample's panel
        values = protein[channel].to_numpy(float)
        ok = np.isfinite(values)
        selected = (labels.to_numpy() == label)[ok]
        observed, expected, fold = fold_enrichment(selected, values[ok])
        low, high = bootstrap_fold(selected, percentiles(values[ok]), settings.n_bootstrap,
                                   settings.confidence, rng)  # fmt: skip
        rows.append(
            {
                "sample_id": sample_id,
                "label": label,
                "protein": channel,
                "n_cells": int(ok.sum()),
                "n_labeled": int(selected.sum()),
                "overlap_observed": observed,
                "overlap_expected": expected,
                "fold_enrichment": fold,
                "fold_ci_low": low,
                "fold_ci_high": high,
            }
        )
    return pd.DataFrame(rows)
