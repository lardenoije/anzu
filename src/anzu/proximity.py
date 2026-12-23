"""Proximity to structures, part A: how cell types and transcripts are spread by distance.

For each structure name (for example plaques), anzu counts cells of each cluster and
transcripts of each gene by their distance to the nearest structure, and divides by the
tissue area at that distance. Distance is used as a continuous variable: the counts are
smoothed with a Gaussian kernel (sigma ``kde_bandwidth_um`` of the structure's settings),
so no distance bands have to be chosen. This is the cell density by distance of the
structures step, done per cluster and per gene.

Two measures, both relative, so features of very different abundance can be compared:

- **Relative density**: the density (count per mm² of tissue) at a distance, divided by
  the density over the whole region. 1 means as common as anywhere in the region; 2
  means twice as dense. A change in overall cell density (for example fewer cells next to
  plaques) moves every cluster's and every gene's relative density.
- **Relative share**: the relative density divided by that of all cells (for clusters) or
  all transcripts (for genes). This is the cluster's share of the cells, or the gene's
  share of the transcripts, at that distance, relative to its share over the region. It
  separates "this cell type gathers here" from "there are more cells here".

Transcripts are counted from Xenium's ``transcripts.parquet`` by their own position,
whichever cell they were assigned to and also when they were assigned to none. This needs
no cell segmentation, so transcripts that a segmentation assigns to the wrong cell do not
matter here. Astronomers measure faint signals in the same way, by stacking the
surroundings of many objects ("stacking").

Definitions are those of the structures step: cells are placed by their
centroid, transcripts by their position, and tissue by pixel center, each at its distance
to the nearest structure outline (0 inside a structure); only the stained region counts,
and tissue and cells closer to censored tissue than to any structure are left out.

Samples and donors: profiles are computed per sample. The sections of one donor (the
sample's ``donor`` setting) are added up (counts and areas), so each donor counts once.
The donors are then combined by averaging their log2 curves, which gives every donor the
same weight whatever its size; the spread between donors is reported with it.

Coordinates are µm in the reference frame; distances are µm; areas are mm².
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from anzu.structure_qc import KDE_STEP_UM, AreaProfile, DistanceField, smooth_counts

#: Distance step (µm) of the curves written to ``tables/proximity_curves.parquet``. The
#: curves are smooth on the scale of the kernel (sigma 5 µm by default), so 2 µm loses
#: nothing and keeps the table small for panels of thousands of genes.
CURVE_STEP_UM: float = 2.0

#: Columns of ``tables/proximity_curves.parquet``.
CURVE_COLUMNS: tuple[str, ...] = (
    "structure", "group", "level", "unit", "feature", "distance_um", "relative_density",
    "relative_share", "n_units",
)  # fmt: skip

#: Columns of ``tables/proximity_summary.csv``.
SUMMARY_COLUMNS: tuple[str, ...] = (
    "structure", "group", "level", "unit", "feature", "count", "density_per_mm2",
    "log2_density_inside", "log2_density_edge", "log2_share_inside", "log2_share_edge",
    "n_units", "log2_share_edge_min", "log2_share_edge_max", "n_higher", "n_lower",
    "n_zero_edge", "n_units_inside", "n_zero_inside", "n_absent", "note",
)  # fmt: skip

#: Most names listed in a note or finding; longer lists are left out or cut.
MAX_NAMES: int = 5


@dataclass
class Profiles:
    """Counts by distance of a set of features (clusters or genes) in one unit.

    Parameters
    ----------
    structure
        Structure name.
    group
        What is counted: a clustering's column name, or ``"transcripts"``.
    level
        ``"sample"`` or ``"donor"``.
    unit
        The sample ID or donor ID.
    features
        Feature names (cluster names or genes).
    edges
        Fine bin edges in µm (:data:`~anzu.structure_qc.KDE_STEP_UM` apart, from 0).
    inside
        Counts inside structures, one per feature.
    bins
        Counts per bin, features by bins (distance above 0).
    beyond
        Counts farther than the last edge, one per feature.
    area
        Tissue area on the same bins.
    members
        The samples added up into this unit.
    """

    structure: str
    group: str
    level: str
    unit: str
    features: list[str]
    edges: np.ndarray
    inside: np.ndarray
    bins: np.ndarray
    beyond: np.ndarray
    area: AreaProfile
    members: list[str] = field(default_factory=list)

    @property
    def total(self) -> np.ndarray:
        """All counts of each feature in the region (inside, binned and beyond)."""
        return self.inside + self.bins.sum(axis=1) + self.beyond


def fine_edges(upper_um: float) -> np.ndarray:
    """Fine bin edges from 0 to ``upper_um`` (rounded up), :data:`KDE_STEP_UM` apart.

    Parameters
    ----------
    upper_um
        Largest distance binned, µm.

    Returns
    -------
    numpy.ndarray
        Bin edges in µm.
    """
    n = int(np.ceil(upper_um / KDE_STEP_UM))
    return np.arange(n + 1) * KDE_STEP_UM


def count_by_distance(
    codes: np.ndarray, distances: np.ndarray, n_features: int, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count items of each feature by distance.

    Parameters
    ----------
    codes
        Feature index of each item (0 to ``n_features - 1``; negative values are skipped).
    distances
        Distance of each item in µm: 0 inside a structure, infinite beyond the map, NaN
        for items that do not count (outside the stained region or censored).
    n_features
        Number of features.
    edges
        Fine bin edges in µm.

    Returns
    -------
    tuple of numpy.ndarray
        Counts inside structures (per feature), per bin (features by bins) and beyond the
        last edge (per feature).
    """
    codes = np.asarray(codes, np.int64)
    distances = np.asarray(distances, float)
    ok = (codes >= 0) & ~np.isnan(distances)
    codes, distances = codes[ok], distances[ok]
    n_bins = len(edges) - 1
    inside = np.bincount(codes[distances == 0], minlength=n_features)
    beyond = np.bincount(codes[distances > edges[-1]], minlength=n_features)
    binned = (distances > 0) & (distances <= edges[-1])
    # Bin i holds edges[i] <= d < edges[i + 1]; the last edge itself goes in the last bin,
    # as in numpy.histogram.
    index = np.minimum(np.searchsorted(edges, distances[binned], side="right") - 1, n_bins - 1)
    flat = codes[binned] * n_bins + index
    bins = np.bincount(flat, minlength=n_features * n_bins).reshape(n_features, n_bins)
    return inside, bins, beyond


def cluster_profiles(
    structure: str,
    group: str,
    sample_id: str,
    clusters: pd.Series,
    distances: pd.DataFrame,
    area: AreaProfile,
    edges: np.ndarray,
) -> Profiles:
    """Count the cells of each cluster by their centroid distance to the nearest structure.

    Parameters
    ----------
    structure
        Structure name.
    group
        The clustering's column name.
    sample_id
        Sample ID.
    clusters
        Cluster of each cell, indexed by ``cell_key`` (categorical; cells without a
        cluster are missing or NaN).
    distances
        The sample's distances to this structure name (``tables/structure_distances``
        columns ``cell_key``, ``centroid_dist_um``, ``in_stained_region``, ``censored``).
    area
        Tissue area by distance of this sample, on ``edges``.
    edges
        Fine bin edges in µm.

    Returns
    -------
    Profiles
        One feature per cluster, in the clustering's category order.
    """
    table = distances.set_index("cell_key")
    counts = (table["in_stained_region"].astype(bool)
              & ~table["censored"].fillna(False).astype(bool))  # fmt: skip
    d = np.where(counts, table["centroid_dist_um"].to_numpy(float), np.nan)
    labels = clusters.reindex(table.index)
    categories = [str(c) for c in clusters.cat.categories]
    codes = pd.Categorical(labels.astype("string"), categories=categories).codes
    inside, bins, beyond = count_by_distance(codes, d, len(categories), edges)
    return Profiles(structure, group, "sample", sample_id, categories, edges, inside, bins,
                    beyond, area, [sample_id])  # fmt: skip


def transcript_profiles(
    structure: str,
    sample_id: str,
    genes: list[str],
    batches: object,
    field_: DistanceField,
    area: AreaProfile,
    edges: np.ndarray,
) -> Profiles:
    """Count the transcripts of each gene by their distance to the nearest structure.

    Parameters
    ----------
    structure
        Structure name.
    sample_id
        Sample ID.
    genes
        Gene names, in the order of the codes the batches give.
    batches
        Iterable of (gene index, x µm, y µm) arrays, for example from
        :func:`anzu.io.xenium.transcript_batches`.
    field_
        The sample's distance map for this structure name.
    area
        Tissue area by distance, on ``edges``.
    edges
        Fine bin edges in µm.

    Returns
    -------
    Profiles
        One feature per gene.
    """
    n = len(genes)
    inside = np.zeros(n, np.int64)
    bins = np.zeros((n, len(edges) - 1), np.int64)
    beyond = np.zeros(n, np.int64)
    for codes, x, y in batches:
        a, b, c = count_by_distance(codes, field_.points(x, y), n, edges)
        inside += a
        bins += b
        beyond += c
    return Profiles(structure, "transcripts", "sample", sample_id, list(genes), edges, inside,
                    bins, beyond, area, [sample_id])  # fmt: skip


def add_profiles(parts: list[Profiles], unit: str) -> Profiles:
    """Add up the profiles of several samples into one donor.

    Counts and areas are summed, which is the same as pooling the sections into one.

    Parameters
    ----------
    parts
        Profiles of the same structure name and group, on the same bins.
    unit
        The donor ID.

    Returns
    -------
    Profiles
        The donor's profiles, with every feature of any sample (zero where a sample lacks
        it).
    """
    features: list[str] = []
    for p in parts:
        features += [f for f in p.features if f not in features]
    n, n_bins = len(features), len(parts[0].edges) - 1
    inside, beyond = np.zeros(n, np.int64), np.zeros(n, np.int64)
    bins = np.zeros((n, n_bins), np.int64)
    for p in parts:
        index = [features.index(f) for f in p.features]
        inside[index] += p.inside
        bins[index] += p.bins
        beyond[index] += p.beyond
    area = AreaProfile(sum(p.area.inside_mm2 for p in parts),
                       np.sum([p.area.bins_mm2 for p in parts], axis=0),
                       sum(p.area.beyond_mm2 for p in parts))  # fmt: skip
    members = [m for p in parts for m in p.members]
    return Profiles(parts[0].structure, parts[0].group, "donor", unit, features,
                    parts[0].edges, inside, bins, beyond, area, members)  # fmt: skip


@dataclass
class Curves:
    """Relative density and relative share by distance of the features of one unit.

    Parameters
    ----------
    profiles
        The counts they come from.
    distance_um
        Bin centers, µm.
    density
        Relative density, features by distances (NaN where too little tissue).
    share
        Relative share, features by distances.
    density_inside, share_inside
        The same inside structures, one per feature.
    density_all
        Relative density of all features together (all cells of the clustering, or all
        transcripts), one value per distance.
    """

    profiles: Profiles
    distance_um: np.ndarray
    density: np.ndarray
    share: np.ndarray
    density_inside: np.ndarray
    share_inside: np.ndarray
    density_all: np.ndarray


def _relative(counts: np.ndarray, area_smooth: np.ndarray, overall: np.ndarray,
              under_kernel_mm2: np.ndarray, min_expected: float) -> np.ndarray:  # fmt: skip
    """Smoothed counts per area, relative to the overall density (NaN where too few)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = counts / area_smooth / overall[:, None]
    expected = under_kernel_mm2[None, :] * overall[:, None]
    relative[~(expected >= min_expected)] = np.nan
    return relative


def relative_curves(profiles: Profiles, bandwidth_um: float, min_expected: float) -> Curves:
    """Relative density and share by distance, as smooth curves (kernel density ratio).

    The counts and the area are smoothed with the same Gaussian kernel (reflected at 0,
    as in the structures step), so their ratio is a density. A curve is left out (NaN)
    where the tissue under the kernel would hold fewer than ``min_expected`` items of the
    feature at its overall density: too little tissue to estimate it.

    Parameters
    ----------
    profiles
        Counts and area by distance.
    bandwidth_um
        The kernel's sigma, µm.
    min_expected
        Fewest expected items under the kernel for a value to be kept.

    Returns
    -------
    Curves
        The curves on the fine bin centers.
    """
    area = profiles.area
    total_area = area.total_mm2
    totals = profiles.total.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        overall = totals / total_area if total_area > 0 else np.full(len(totals), np.nan)
    area_smooth = smooth_counts(area.bins_mm2, bandwidth_um)
    # The estimate at d rests on the tissue under the kernel, about sqrt(2 pi) sigma µm
    # wide (the same rule as the cell density of the structures step).
    under_kernel = area_smooth / KDE_STEP_UM * np.sqrt(2 * np.pi) * bandwidth_um
    counts_smooth = smooth_counts(profiles.bins, bandwidth_um)
    density = _relative(counts_smooth, area_smooth, overall, under_kernel, min_expected)
    # All features together: all cells of the clustering, or all transcripts.
    all_overall = np.array([totals.sum() / total_area]) if total_area > 0 else np.array([np.nan])
    all_density = _relative(counts_smooth.sum(axis=0, keepdims=True), area_smooth,
                            all_overall, under_kernel, min_expected)  # fmt: skip
    with np.errstate(invalid="ignore", divide="ignore"):
        share = density / all_density
        inside_rel = profiles.inside / area.inside_mm2 / overall
        all_inside = profiles.inside.sum() / area.inside_mm2 / all_overall[0]
    enough = area.inside_mm2 * overall >= min_expected
    inside_rel = np.where(enough, inside_rel, np.nan)
    all_inside = all_inside if area.inside_mm2 * all_overall[0] >= min_expected else np.nan
    centers = profiles.edges[:-1] + KDE_STEP_UM / 2
    return Curves(profiles, centers, density, share, inside_rel, inside_rel / all_inside,
                  all_density[0])  # fmt: skip


def log2_ratio(values: np.ndarray) -> np.ndarray:
    """log2 with 0 and negative values as NaN."""
    values = np.asarray(values, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(values > 0, np.log2(values), np.nan)


@dataclass
class Combined:
    """Donors combined: the mean of their log2 curves, with the spread between them.

    Parameters
    ----------
    structure, group
        Structure name and what is counted.
    features
        Feature names.
    distance_um
        Bin centers, µm.
    log2_density, log2_share
        Mean over donors of the log2 relative density and share, features by distances,
        over the same donors along each curve (:func:`mean_of_same_donors`); NaN where one
        of them has no value, or where half or more of the donors with enough tissue have
        none of the feature (:func:`mean_curves`).
    log2_density_inside, log2_share_inside
        The same means inside the structures, one per feature, over the donors with a value.
    n_units
        Donors behind the mean, features by distances (for the share).
    donors
        The donors' curves.
    """

    structure: str
    group: str
    features: list[str]
    distance_um: np.ndarray
    log2_density: np.ndarray
    log2_share: np.ndarray
    log2_density_inside: np.ndarray
    log2_share_inside: np.ndarray
    n_units: np.ndarray
    donors: list[Curves]


def align_features(values: np.ndarray, own: list[str], features: list[str]) -> np.ndarray:
    """Rows of ``values`` (one per feature in ``own``) reordered to ``features``, NaN-filled."""
    out = np.full((len(features), *values.shape[1:]), np.nan)
    index = {f: k for k, f in enumerate(own)}
    for k, f in enumerate(features):
        if f in index:
            out[k] = values[index[f]]
    return out


def mean_of_same_donors(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average curves over donors, with the same donors along the whole curve.

    Averaging whichever donors have a value at each distance makes the mean jump where a
    donor's curve starts or ends, which looks like an effect of distance. So each feature's
    donors are fixed: those with a value at the nearest distance where at least half of all
    donors have one (normally the structure's edge). The mean is missing where any of them
    has no value.

    Parameters
    ----------
    stack
        log2 curves, donors by features by distances (NaN where missing).

    Returns
    -------
    tuple of numpy.ndarray
        The mean, and the number of donors behind it (0 where the mean is missing), both
        features by distances.
    """
    finite = np.isfinite(stack)
    need = max(1, int(np.ceil(len(stack) / 2)))
    enough = finite.sum(axis=0) >= need
    start = enough.argmax(axis=1)  # first distance with enough donors, per feature
    features = np.arange(stack.shape[1])
    chosen = finite[:, features, start] & enough.any(axis=1)  # donors by features
    size = chosen.sum(axis=0)
    # Present at a distance: all chosen donors have a value there.
    present = (finite | ~chosen[:, :, None]).all(axis=0) & (size > 0)[:, None]
    total = np.where(chosen[:, :, None] & finite, stack, 0.0).sum(axis=0)
    mean = np.where(present, total / np.maximum(size, 1)[:, None], np.nan)
    return mean, np.where(present, size[:, None], 0)


def mean_curves(ratio: np.ndarray, density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average the donors' curves on the log2 scale, without hiding depletion.

    Where half or more of the donors with enough tissue have none of the feature, the mean
    is missing (:func:`_half_zero`). Those distances are taken out before the donors of the
    mean are chosen: otherwise the few donors with the feature at the edge would be chosen
    there, and the curve further out would be theirs alone. Now they are the donors with a
    value where the curve starts, including those that were zero only closer to the
    structures. A donor that is still zero there is left out of the whole curve.

    Parameters
    ----------
    ratio
        Relative density or share (not log), donors by features by distances.
    density
        Relative density, same shape. It decides which donors are zero, also for the share:
        a donor without any feature at a place has a density of 0 there but no share.

    Returns
    -------
    tuple of numpy.ndarray
        The mean log2 curves and the number of donors behind them, as in
        :func:`mean_of_same_donors`.
    """
    return mean_of_same_donors(np.where(_half_zero(density), np.nan, log2_ratio(ratio)))


def _mean_inside(ratio: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Average the donors' values inside the structures, by the same rule as the curves.

    Parameters
    ----------
    ratio
        Relative density or share (not log) inside the structures, donors by features.
    density
        Relative density inside the structures, same shape (see :func:`mean_curves`).

    Returns
    -------
    numpy.ndarray
        Mean log2 ratio per feature over the donors with a value.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # features without values give NaN
        return np.array([np.nan if hidden else np.nanmean(log2_ratio(values))
                         for values, hidden in zip(ratio.T, _half_zero(density),
                                                   strict=True)])  # fmt: skip


def combine_donors(donors: list[Curves]) -> Combined:
    """Average the donors' log2 curves, every donor with the same weight.

    Parameters
    ----------
    donors
        Curves of each donor, for one structure name and group.

    Returns
    -------
    Combined
        The mean curves, each over the same donors along its whole length
        (:func:`mean_curves`), and the means inside the structures.
    """
    features: list[str] = []
    for c in donors:
        features += [f for f in c.profiles.features if f not in features]

    def stack(measure: str) -> np.ndarray:
        # Ratios, not logs: log2 would turn a 0 (none of the feature) into NaN (too little tissue).
        return np.stack([align_features(getattr(c, measure), c.profiles.features, features)
                         for c in donors])  # fmt: skip

    density, inside = stack("density"), stack("density_inside")
    mean_d, _ = mean_curves(density, density)
    mean_s, n = mean_curves(stack("share"), density)
    first = donors[0].profiles
    return Combined(first.structure, first.group, features, donors[0].distance_um, mean_d,
                    mean_s, _mean_inside(inside, inside),
                    _mean_inside(stack("share_inside"), inside), n, donors)  # fmt: skip


def _on_grid(distance_um: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Pick the curve values at the bin centers nearest to the grid distances."""
    index = np.clip(np.searchsorted(distance_um, grid), 0, len(distance_um) - 1)
    return values[:, index]


def curve_table(combined: Combined, upper_um: float, step_um: float = CURVE_STEP_UM,
                with_samples: list[Curves] | None = None) -> pd.DataFrame:  # fmt: skip
    """Long table of the curves: per donor (and sample) and for all donors together.

    Parameters
    ----------
    combined
        The combined curves (with the donors' curves).
    upper_um
        Largest distance written, µm.
    step_um
        Distance step, µm. The first row of each curve is at 0 µm: the value at the
        structure's edge (the first bin center).
    with_samples
        Per-sample curves to add (when some donor has several sections).

    Returns
    -------
    pandas.DataFrame
        Columns :data:`CURVE_COLUMNS`. Relative density and share are ratios (1 = as over
        the whole region); for all donors together they are the geometric mean over donors.
    """
    grid = np.arange(0, upper_um + step_um / 2, step_um)
    parts = []

    def add(level: str, unit: str, features: list[str], density: np.ndarray,
            share: np.ndarray, n_units: np.ndarray | int) -> None:  # fmt: skip
        d = _on_grid(combined.distance_um, density, grid)
        s = _on_grid(combined.distance_um, share, grid)
        n = (_on_grid(combined.distance_um, n_units, grid) if isinstance(n_units, np.ndarray)
             else np.full(d.shape, n_units))  # fmt: skip
        parts.append(pd.DataFrame({
            "structure": combined.structure, "group": combined.group, "level": level,
            "unit": unit, "feature": np.repeat(features, len(grid)),
            "distance_um": np.tile(grid, len(features)),
            "relative_density": d.ravel().astype(np.float32),
            "relative_share": s.ravel().astype(np.float32),
            "n_units": n.ravel().astype(np.int32),
        }))  # fmt: skip

    for c in with_samples or []:
        p = c.profiles
        add("sample", p.unit, p.features, c.density, c.share, 1)
    for c in combined.donors:
        p = c.profiles
        add("donor", p.unit, p.features, c.density, c.share, 1)
    add("all donors", "all", combined.features, 2.0**combined.log2_density,
        2.0**combined.log2_share, combined.n_units)  # fmt: skip
    table = pd.concat(parts, ignore_index=True)
    for column in ("structure", "group", "level", "unit", "feature"):
        table[column] = table[column].astype("category")
    return table[list(CURVE_COLUMNS)]


def _counts(density_inside: np.ndarray, density_edge: np.ndarray, share_edge: np.ndarray,
            total: np.ndarray) -> dict[str, int]:  # fmt: skip
    """Count donors by what one feature does inside the structures and at their edge.

    A relative density is NaN where too little tissue was measured and exactly 0 where there
    was enough tissue but none of the feature. These are different results, so they are
    counted apart.

    Parameters
    ----------
    density_inside, density_edge
        Relative density of the feature, one value per donor (or a single donor or sample).
    share_edge
        Relative share at the edge, one value per donor.
    total
        The feature's count in each donor's whole region (NaN where the donor lacks it).

    Returns
    -------
    dict
        The count columns of :data:`SUMMARY_COLUMNS`.
    """
    return {
        "n_units": int(np.isfinite(density_edge).sum()),
        # A share of 0 is below 1, so a donor without the feature at the edge counts as lower.
        # Without any feature there, the share is 0 / 0 = NaN: neither higher nor lower.
        "n_higher": int((share_edge > 1).sum()), "n_lower": int((share_edge < 1).sum()),
        "n_zero_edge": int((density_edge == 0).sum()),
        "n_units_inside": int(np.isfinite(density_inside).sum()),
        "n_zero_inside": int((density_inside == 0).sum()),
        "n_absent": int((~(total > 0)).sum()),
    }  # fmt: skip


def _half_zero(density: np.ndarray) -> np.ndarray:
    """Whether half or more of the donors with enough tissue have none of the feature.

    Parameters
    ----------
    density
        Relative density, donors along the first axis (NaN: too little tissue). Any other
        axes are features and distances.

    Returns
    -------
    numpy.ndarray
        For each feature and distance (a single value without them), True when an average
        over the other donors would hide the depletion.
    """
    zero = (density == 0).sum(axis=0)
    return (zero > 0) & (2 * zero >= np.isfinite(density).sum(axis=0))


def _words(group: str) -> tuple[str, str]:
    """Name what a group counts: ("transcripts", "gene") or ("cells", "cluster")."""
    return ("transcripts", "gene") if group == "transcripts" else ("cells", "cluster")


def _unit_note(group: str, density: tuple[float, float], share: tuple[float, float],
               total: float) -> str:  # fmt: skip
    """Explain the missing values of one donor or sample in the summary table.

    Parameters
    ----------
    group
        What is counted (a clustering's column name or ``"transcripts"``).
    density, share
        Relative density and share of the feature, inside the structures and at their edge.
    total
        The feature's count in the whole region.

    Returns
    -------
    str
        One sentence per place without a value, or an empty string.
    """
    items, kind = _words(group)
    if not total > 0:
        return f"No {items} of this {kind} anywhere, so log2 values are NaN."
    notes = []
    for place, d, s in zip(("Inside", "Edge"), density, share, strict=True):
        if np.isnan(d):
            notes.append(f"{place}: too little tissue (fewer {items} of this {kind} expected than "
                         "min_expected), so log2 values are NaN.")  # fmt: skip
        elif d == 0 and np.isnan(s):  # nothing at all there: a share of 0 / 0
            notes.append(f"{place}: enough tissue but no {items} of any {kind} there, so no share "
                         "to compare and log2 values are NaN.")  # fmt: skip
        elif d == 0:
            notes.append(f"{place}: enough tissue but zero {items} of this {kind}, so log2 values "
                         "are NaN.")  # fmt: skip
    return " ".join(notes)


def _donors_note(group: str, units: list[str], density: tuple[np.ndarray, np.ndarray],
                 share: tuple[np.ndarray, np.ndarray], total: np.ndarray) -> str:  # fmt: skip
    """Explain zeros and missing averages of one feature over all donors.

    Parameters
    ----------
    group
        What is counted (a clustering's column name or ``"transcripts"``).
    units
        Donor IDs.
    density, share
        Relative density and share of the feature, inside the structures and at their edge,
        each with one value per donor.
    total
        The feature's count in each donor's region (NaN where the donor lacks it).

    Returns
    -------
    str
        One sentence per place with a zero donor or a missing average, and one for absent
        donors; an empty string when there is nothing to explain.
    """
    items, kind = _words(group)
    n = len(units)
    absent = ~(total > 0)

    def some(which: np.ndarray, of: int, what: str = "") -> str:
        # "2 of 3 donors with enough tissue (D2, D3)"; the names only when there are few.
        chosen = [u for u, w in zip(units, which, strict=True) if w]
        names = f" ({', '.join(chosen)})" if len(chosen) <= MAX_NAMES else ""
        return f"{len(chosen)} of {of}{what}{names}"

    def donors(count: int) -> str:
        return " donor" if count == 1 else " donors"

    notes = []
    for place, d, s in zip(("Inside", "Edge"), density, share, strict=True):
        zero, n_enough = d == 0, int(np.isfinite(d).sum())
        n_value = n_enough - int(zero.sum())
        if absent.all():
            continue  # one sentence for both places, below
        if n_enough == 0:
            notes.append(f"{place}: too little tissue in every donor with {items} of this {kind} "
                         "(fewer expected than min_expected), so averages are NaN.")  # fmt: skip
            continue
        nothing = zero & np.isnan(s)  # no feature at all there: a share of 0 / 0
        parts = []
        if zero.any():
            who = some(zero, n_enough, donors(n_enough) + " with enough tissue")
            parts.append(f"zero {items} of this {kind} in {who}")
        if _half_zero(d):
            parts.append("that is half or more, so averages are NaN")
        elif place == "Edge" and 2 * n_value < n:
            # mean_of_same_donors needs a value in half of all donors, not only those with tissue.
            parts.append(f"only {n_value} of all {n} donors with a value (at least half needed), "
                         "so averages are NaN")  # fmt: skip
        elif zero.any():
            # Without a share, a donor says nothing about the direction of the share averages.
            higher = "" if (zero == nothing).all() else f" and are higher than with all {n_enough}"
            parts.append(f"averages use only the other {n_value}{higher}")
        if nothing.any():
            parts.append(f"no {items} of any {kind} there in {some(nothing, n_enough)}, "
                         "so no share to compare")  # fmt: skip
        if parts:
            notes.append(f"{place}: {'; '.join(parts)}.")
    if absent.any():
        # A gene may be missing from a donor's panel; clusters are the same list in every sample.
        unmeasured = ", or not measured" if group == "transcripts" else ""
        result = ", so averages are NaN" if absent.all() else ""
        notes.append(f"No {items} of this {kind} anywhere{unmeasured}: "
                     f"{some(absent, n, donors(n))}{result}.")  # fmt: skip
    return " ".join(notes)


def summary_table(combined: Combined, with_samples: list[Curves] | None = None) -> pd.DataFrame:
    """One row per feature and unit: counts, overall density and the values at the edge.

    "Edge" is the curve at the structure's edge (the first bin center, 0.25 µm; with the
    kernel this averages roughly the first two kernel widths). "Inside" is the density
    inside the structures.

    Parameters
    ----------
    combined
        The combined curves (with the donors' curves).
    with_samples
        Per-sample curves to add.

    Returns
    -------
    pandas.DataFrame
        Columns :data:`SUMMARY_COLUMNS`. For all donors together, the log2 values are the
        means over the donors with a value there, and ``log2_share_edge_min`` and ``_max``
        their range. A donor with enough tissue but none of the feature has no log2 value:
        it is counted in ``n_zero_inside`` or ``n_zero_edge``, and a mean is NaN when half
        or more of the donors with enough tissue (``n_units_inside``, ``n_units``) are
        zero. ``n_higher`` and ``n_lower`` count the donors with a share at the edge above
        and below 1 (zero is below). ``n_absent`` counts the donors without the feature in
        their whole region. ``note`` explains zeros and missing values in words. Donor and
        sample rows have the same counts, as 0 or 1.
    """
    rows = []

    def unit_rows(level: str, c: Curves) -> None:
        p = c.profiles
        area = p.area.total_mm2
        total = p.total  # summed on each access: once per unit, not once per gene
        for k, feature in enumerate(p.features):
            counts = _counts(c.density_inside[k:k + 1], c.density[k:k + 1, 0],
                             c.share[k:k + 1, 0], total[k:k + 1])  # fmt: skip
            rows.append({
                "structure": p.structure, "group": p.group, "level": level, "unit": p.unit,
                "feature": feature, "count": int(total[k]),
                "density_per_mm2": total[k] / area if area > 0 else np.nan,
                "log2_density_inside": log2_ratio(c.density_inside[k]),
                "log2_density_edge": log2_ratio(c.density[k, 0]),
                "log2_share_inside": log2_ratio(c.share_inside[k]),
                "log2_share_edge": log2_ratio(c.share[k, 0]), **counts,
                "note": _unit_note(p.group, (c.density_inside[k], c.density[k, 0]),
                                   (c.share_inside[k], c.share[k, 0]), total[k]),
            })  # fmt: skip

    for c in with_samples or []:
        unit_rows("sample", c)
    for c in combined.donors:
        unit_rows("donor", c)

    def per_donor(values: object) -> np.ndarray:
        # One value per donor and feature (donors by features), NaN where missing.
        return np.stack([align_features(np.asarray(values(c), float)[:, None],
                                      c.profiles.features, combined.features)[:, 0]
                         for c in combined.donors])  # fmt: skip

    # Ratios, not logs: log2 would turn a 0 (none of the feature) into NaN (too little tissue).
    edge_d, edge_s = per_donor(lambda c: c.density[:, 0]), per_donor(lambda c: c.share[:, 0])
    inside_d = per_donor(lambda c: c.density_inside)
    inside_s = per_donor(lambda c: c.share_inside)
    totals = per_donor(lambda c: c.profiles.total)
    units = [c.profiles.unit for c in combined.donors]
    for k, feature in enumerate(combined.features):
        edge = log2_ratio(edge_s[:, k])
        finite = edge[np.isfinite(edge)]
        rows.append({
            "structure": combined.structure, "group": combined.group,
            "level": "all donors", "unit": "all", "feature": feature,
            "count": int(np.nansum(totals[:, k])), "density_per_mm2": np.nan,
            # The averages that the figures draw, so that table and figures agree.
            "log2_density_inside": combined.log2_density_inside[k],
            "log2_density_edge": combined.log2_density[k, 0],
            "log2_share_inside": combined.log2_share_inside[k],
            "log2_share_edge": combined.log2_share[k, 0],
            "log2_share_edge_min": finite.min() if len(finite) else np.nan,
            "log2_share_edge_max": finite.max() if len(finite) else np.nan,
            **_counts(inside_d[:, k], edge_d[:, k], edge_s[:, k], totals[:, k]),
            "note": _donors_note(combined.group, units, (inside_d[:, k], edge_d[:, k]),
                                 (inside_s[:, k], edge_s[:, k]), totals[:, k]),
        })  # fmt: skip
    table = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    numbers = [c for c in SUMMARY_COLUMNS if c.startswith(("log2_", "density_"))]
    table[numbers] = table[numbers].astype(float)  # 0-d arrays from numpy become floats
    return table


def zero_donors_message(summary: pd.DataFrame) -> str | None:
    """Say which features some donors lack near the structures, and how to read that.

    Parameters
    ----------
    summary
        Rows of one structure name and group (:func:`summary_table`).

    Returns
    -------
    str or None
        One message for all features together, or None when no donor is zero.
    """
    everyone = summary[summary["level"] == "all donors"]
    zero = everyone[(everyone["n_zero_inside"] > 0) | (everyone["n_zero_edge"] > 0)]
    if zero.empty:
        return None
    group = everyone["group"].iloc[0]
    items, kind = _words(group)
    features = zero["feature"].tolist()
    # A clustering has few clusters, so name them; of genes a few examples are enough.
    limit = 3 if group == "transcripts" else MAX_NAMES
    listed = ", ".join(features[:limit])
    if len(features) > limit:
        listed = f"for example {listed}"
    have = "has" if len(features) == 1 else "have"
    return (f"{everyone['structure'].iloc[0]}, {group}: {len(features)} of {len(everyone)} "
            f"{kind}s ({listed}) {have} no {items} inside the structures, or none at their edge, "
            "in at least one donor, although there is enough tissue. That is a sign of "
            f"depletion, not missing data, unless the donor has no {items} of any {kind} there "
            "(the note then says so). The log2 averages leave such donors out, so they are "
            "higher than they would be with them, or NaN when half or more of the donors with "
            "enough tissue are zero. See the column note in "
            "tables/proximity_summary.csv")  # fmt: skip


def top_features(summary: pd.DataFrame, n: int) -> tuple[list[str], list[str]]:
    """Pick the features most raised and most lowered at the edge, all donors together.

    Ranked by the mean log2 relative share at the edge; features without a value are left
    out.

    Parameters
    ----------
    summary
        Rows of one structure name and group (:func:`summary_table`).
    n
        Features per direction.

    Returns
    -------
    tuple of list of str
        Highest first, and lowest first. A feature appears in at most one list.
    """
    rows = summary[(summary["level"] == "all donors") & np.isfinite(summary["log2_share_edge"])]
    rows = rows.sort_values("log2_share_edge")
    higher = rows[rows["log2_share_edge"] > 0].iloc[::-1]["feature"].head(n).tolist()
    lower = rows[rows["log2_share_edge"] < 0]["feature"].head(n).tolist()
    return higher, lower
