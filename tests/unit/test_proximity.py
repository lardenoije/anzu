"""Proximity to structures, part A: densities of clusters and transcripts by distance.

Synthetic geometry as in the stage 4 tests: a 510 µm square section on the grids of a
Xenium sample (0.85 µm segmentation pixels, 1.7 µm mask pixels) with one disk-shaped
structure of radius 20 µm at its center. Points spread evenly must give a relative
density of 1 at every distance, because the points and the tissue area are placed with the
same distance map; points added near the disk must show up as a raised density there.
"""

import itertools
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from anzu.plots import proximity as plots
from anzu.proximity import (
    CURVE_COLUMNS,
    SUMMARY_COLUMNS,
    Profiles,
    add_profiles,
    cluster_profiles,
    combine_donors,
    count_by_distance,
    curve_table,
    fine_edges,
    mean_of_same_donors,
    relative_curves,
    summary_table,
    top_features,
    transcript_profiles,
    zero_donors_message,
)
from anzu.structure_qc import AreaProfile, distance_field
from anzu.structure_segmentation import rasterize_polygons
from anzu.structures import mask_grid

REF_PX = 0.2125
SEG = mask_grid(REF_PX, (2400, 2400), 0.85)  # 600 × 600 pixels, 510 µm
MASK = mask_grid(REF_PX, (2400, 2400), 1.7)
CENTER, RADIUS = (255.0, 255.0), 20.0
UPPER = 150.0  # µm: distances binned up to here

#: Limits of the distance map whose stored value (the limit plus a pixel, float32) is
#: rounded down (100.85) and up (150.85): both must be recognized as "beyond the limit".
UPPERS_FLOAT32 = [100.0, 150.0]

#: Censored from x = 330 µm: the first mask pixel whose center lies beyond it starts here.
CENSOR_EDGE_UM = 329.8


def _labels():
    labels, _ = rasterize_polygons([Point(CENTER).buffer(RADIUS, quad_segs=64)], SEG)
    return labels


def _field(workdir, censor_from_x=None, upper=UPPER):
    x = (np.arange(MASK.shape[1]) + 0.5) * MASK.pixel_um
    censor = np.zeros(MASK.shape, bool)
    if censor_from_x is not None:
        censor[:, x >= censor_from_x] = True
    return distance_field(_labels(), SEG, ~censor, censor, MASK, upper, Path(workdir))


def _uniform_points(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 510, n), rng.uniform(0, 510, n)


def test_count_by_distance():
    edges = np.array([0.0, 1.0, 2.0])
    codes = np.array([0, 0, 1, 1, 1, 0, -1])
    d = np.array([0.0, 0.5, 2.0, 1.0, np.inf, np.nan, 0.5])
    inside, bins, beyond = count_by_distance(codes, d, 2, edges)
    assert inside.tolist() == [1, 0]
    # 2.0 is the last edge: it goes in the last bin, as in numpy.histogram.
    assert bins.tolist() == [[1, 0], [0, 2]]
    assert beyond.tolist() == [0, 1]  # NaN and negative codes are skipped


def _profiles(bins, inside=None, area_bins=None, unit="A", features=None):
    bins = np.asarray(bins, np.int64)
    n_f, n_b = bins.shape
    edges = np.arange(n_b + 1) * 0.5
    area_bins = np.full(n_b, 0.01) if area_bins is None else np.asarray(area_bins, float)
    inside = np.zeros(n_f, np.int64) if inside is None else np.asarray(inside, np.int64)
    return Profiles("plaques", "transcripts", "sample", unit,
                    features or [f"g{k}" for k in range(n_f)], edges, inside, bins,
                    np.zeros(n_f, np.int64), AreaProfile(0.0, area_bins, 0.0), [unit])  # fmt: skip


def test_flat_counts_give_a_relative_density_of_one():
    p = _profiles(np.full((2, 400), 100))
    c = relative_curves(p, 5.0, 50.0)
    assert np.allclose(c.density, 1.0) and np.allclose(c.share, 1.0)


def test_a_raised_gene_shows_in_density_and_share():
    bins = np.full((2, 400), 100)
    bins[0, :20] = 400  # gene g0: four times as dense within 10 µm
    c = relative_curves(_profiles(bins), 5.0, 50.0)
    # Relative to its density over the whole region, g0 is raised at the edge and lowered
    # far away (its extra transcripts raise its overall density).
    assert c.density[0, 0] > 2.5 and c.density[0, -1] < 1
    # Its share of all transcripts is raised at the edge, the other gene's lowered.
    assert c.share[0, 0] > 1.4 and c.share[1, 0] < 0.8
    assert c.density_all[0] > 1


def test_too_little_tissue_leaves_the_curve_out():
    p = _profiles(np.full((2, 400), 1))
    c = relative_curves(p, 5.0, 50.0)
    # About 21 expected items under the kernel: below 50, so no estimate.
    assert np.isnan(c.density).all()


def test_donors_add_counts_and_combine_on_the_log_scale():
    a = _profiles(np.full((1, 400), 100), unit="s1", features=["g0"])
    b = _profiles(np.full((1, 400), 300), unit="s2", features=["g0"])
    donor = add_profiles([a, b], "D1")
    assert donor.level == "donor" and donor.members == ["s1", "s2"]
    assert donor.bins.sum() == 400 * 400 and np.isclose(donor.area.bins_mm2.sum(), 8.0)
    up = _profiles(np.r_[[np.r_[np.full(20, 400), np.full(380, 100)]]], features=["g0"],
                   unit="D2")  # fmt: skip
    other = _profiles(np.full((1, 400), 100), features=["g1"], unit="D3")
    curves = [relative_curves(p, 5.0, 50.0) for p in (donor, up, other)]
    combined = combine_donors(curves)
    assert combined.features == ["g0", "g1"]
    # g0 has values in two of three donors (at least half): the mean of their log2 curves.
    expected = np.mean([np.log2(curves[0].density[0, 0]), np.log2(curves[1].density[0, 0])])
    assert np.isclose(combined.log2_density[0, 0], expected)
    # g1 is in one donor only: fewer than half, no combined value.
    assert np.isnan(combined.log2_density[1]).all()


def test_a_donor_joining_late_does_not_make_the_mean_jump():
    """The mean keeps the same donors, so a curve that starts later cannot shift it."""
    nan = np.nan
    stack = np.array([
        [[1.0, 1.0, 1.0, 1.0], [nan, nan, nan, nan]],
        [[3.0, 3.0, 3.0, nan], [nan, 2.0, 2.0, 2.0]],
        [[nan, nan, 9.0, 9.0], [nan, 4.0, nan, 4.0]],
    ])  # donors by features by distances  # fmt: skip
    mean, n = mean_of_same_donors(stack)
    # Donors 1 and 2 from the edge on; donor 3 joins later and is left out; the mean ends
    # where donor 2 ends.
    np.testing.assert_array_equal(mean[0], [2, 2, 2, nan])
    np.testing.assert_array_equal(n[0], [2, 2, 2, 0])
    # The second feature starts where two donors have values, and skips donor 3's gap.
    np.testing.assert_array_equal(mean[1], [nan, 3, nan, 3])
    # One donor only (of three): never combined.
    assert np.isnan(mean_of_same_donors(stack[:, 1:] * [[[1]], [[1]], [[nan]]])[0]).all()


def test_tables_and_top_features():
    bins = np.full((3, 400), 100)
    bins[0, :20] = 400
    bins[2, :20] = 20
    curves = [relative_curves(_profiles(bins, unit=u), 5.0, 50.0) for u in ("D1", "D2")]
    combined = combine_donors(curves)
    curves_t = curve_table(combined, 100.0)
    assert list(curves_t.columns) == list(CURVE_COLUMNS)
    assert set(curves_t["level"]) == {"donor", "all donors"}
    assert curves_t["distance_um"].max() == 100.0
    summary = summary_table(combined)
    assert list(summary.columns) == list(SUMMARY_COLUMNS)
    everyone = summary[summary["level"] == "all donors"].set_index("feature")
    assert everyone.loc["g0", "n_higher"] == 2 and everyone.loc["g2", "n_lower"] == 2
    assert top_features(summary, 1) == (["g0"], ["g2"])


def test_points_and_area_use_the_same_distances():
    # Evenly spread transcripts of one gene: the same density at every distance.
    x, y = _uniform_points(400_000)
    with tempfile.TemporaryDirectory() as work:
        field = _field(work)
        edges = fine_edges(UPPER)
        (area,) = field.area_histograms(edges)
        p = transcript_profiles("plaques", "S", ["g0"], [(np.zeros(len(x), np.int32), x, y)],
                                field, area, edges)  # fmt: skip
        # Inside the disk: about pi r² of the section's area, and its points.
        assert area.inside_mm2 == pytest.approx(np.pi * RADIUS**2 / 1e6, rel=0.02)
    assert np.isclose(area.total_mm2, 0.51**2, rtol=1e-3)
    c = relative_curves(p, 5.0, 50.0)
    finite = np.isfinite(c.density[0])
    assert finite[: int(100 / 0.5)].all()
    assert np.allclose(c.density[0, finite], 1.0, atol=0.08)
    assert c.density_inside[0] == pytest.approx(1.0, abs=0.08)


def test_censored_tissue_and_points_are_left_out_together():
    x, y = _uniform_points(400_000, seed=1)
    with tempfile.TemporaryDirectory() as work:
        field = _field(work, censor_from_x=330.0)
        d = field.points(x, y)
        edges = fine_edges(UPPER)
        (area,) = field.area_histograms(edges)
    # Points past the censored line (and those nearer it than the disk) do not count.
    near_disk = (np.hypot(x - CENTER[0], y - CENTER[1]) < 60) & (x < 270)
    assert np.isnan(d[x >= 330]).all() and np.isfinite(d[near_disk]).all()
    assert area.total_mm2 < 0.51**2 * 0.7
    inside, bins, beyond = count_by_distance(np.zeros(len(x), int), d, 1, edges)
    prof = Profiles("plaques", "transcripts", "sample", "S", ["g0"], edges, inside, bins,
                    beyond, area, ["S"])  # fmt: skip
    c = relative_curves(prof, 5.0, 50.0)
    finite = np.isfinite(c.density[0])
    assert np.allclose(c.density[0, finite], 1.0, atol=0.08)


@pytest.mark.parametrize("upper", UPPERS_FLOAT32)
def test_far_points_count_only_where_no_censored_tissue_is_closer(upper, tmp_path):
    """Beyond the map's limit, points and tissue still follow the true distances."""
    field = _field(tmp_path, censor_from_x=330.0, upper=upper)
    x, y = _uniform_points(200_000, seed=2)
    d = field.points(x, y)
    to_disk = np.hypot(x - CENTER[0], y - CENTER[1]) - RADIUS
    to_censor = CENSOR_EDGE_UM - x
    # Both distances are read from 1.7 µm mask pixels, each accurate to about a pixel: leave
    # out the points where they differ by less than two pixels.
    margin = 2 * MASK.pixel_um
    far = to_disk > upper + margin
    closer, farther = to_disk < to_censor - margin, to_disk > to_censor + margin
    assert (far & closer).sum() > 10_000 and (far & farther).sum() > 10_000
    assert np.isinf(d[far & closer]).all()
    assert np.isnan(d[far & farther]).all()
    # The tissue area keeps the same pixels as the points.
    rows, cols = np.floor(y / SEG.pixel_um).astype(int), np.floor(x / SEG.pixel_um).astype(int)
    tile_d, keep = field.tile(0, SEG.shape[0], 0, SEG.shape[1])
    assert np.array_equal(keep[rows, cols], ~np.isnan(d))
    assert np.array_equal(tile_d[rows, cols][~np.isnan(d)], d[~np.isnan(d)])


def test_censored_tissue_needs_the_uncapped_distances(tmp_path):
    """Without them, tissue beyond the limit cannot be judged: an error, not a guess."""
    field = _field(tmp_path, censor_from_x=330.0)
    with pytest.raises(ValueError, match="distance to the structures on the mask grid"):
        replace(field, far=None)
    # Nothing censored: they are not needed, and not computed.
    assert _field(tmp_path).far is None


@pytest.mark.parametrize("upper", UPPERS_FLOAT32)
def test_evenly_spread_cells_have_a_flat_density_with_censored_tissue(upper, tmp_path):
    """Cells carry exact distances: the area must follow them beyond the map's limit."""
    field = _field(tmp_path, censor_from_x=330.0, upper=upper)
    edges = fine_edges(upper)
    (area,) = field.area_histograms(edges)
    # One cell per 2 × 2 µm, with the distances the structures step measures.
    c = np.arange(1, 510, 2.0)
    x, y = (a.ravel() for a in np.meshgrid(c, c))
    dist = np.maximum(np.hypot(x - CENTER[0], y - CENTER[1]) - RADIUS, 0)
    keys = [f"S:{i}" for i in range(len(x))]
    cells = pd.DataFrame({
        "cell_key": keys, "centroid_dist_um": dist,
        "in_stained_region": x < CENSOR_EDGE_UM,
        "censored": pd.array(CENSOR_EDGE_UM - x < dist, dtype="boolean"),
    })  # fmt: skip
    clusters = pd.Series(pd.Categorical(["a"] * len(x)), index=keys)
    p = cluster_profiles("plaques", "rna:leiden", "S", clusters, cells, area, edges)
    assert p.total[0] / area.total_mm2 == pytest.approx(250_000, rel=0.02)
    density = relative_curves(p, 5.0, 50.0).density[0]
    assert np.isfinite(density).all() and np.allclose(density, 1.0, atol=0.08)


def test_cluster_profiles_count_cells_in_the_region():
    distances = pd.DataFrame({
        "cell_key": ["S:1", "S:2", "S:3", "S:4"],
        "centroid_dist_um": [0.0, 3.0, 3.0, 200.0],
        "in_stained_region": [True, True, False, True],
        "censored": pd.array([False, False, False, pd.NA], dtype="boolean"),
    })  # fmt: skip
    clusters = pd.Series(pd.Categorical(["a", "b", "a", "b"], categories=["a", "b"]),
                         index=["S:1", "S:2", "S:3", "S:4"])  # fmt: skip
    edges = fine_edges(10.0)
    area = AreaProfile(0.01, np.full(len(edges) - 1, 0.01), 0.1)
    p = cluster_profiles("plaques", "rna:leiden", "S", clusters, distances, area, edges)
    assert p.features == ["a", "b"]
    assert p.inside.tolist() == [1, 0] and p.bins.sum(axis=1).tolist() == [0, 1]
    assert p.beyond.tolist() == [0, 1]  # unknown censoring counts as not censored


# ---- Donors with enough tissue but no cells of a feature ("zero donors") ------------------

#: Bins next to the structures that the kernel (5 µm, cut at 20 µm) reaches from the edge,
#: with some margin: 30 µm.
NEAR_BINS = 60


def _region(unit, counts, group="rna:leiden", level="donor", inside_mm2=0.1, near_mm2=0.01):
    """Counts of one unit: per feature (inside, per bin near the structures, per bin far).

    A region of 4.1 mm² by default: 0.1 inside, and 400 bins of 0.01. At 1000 items per
    mm², 100 are expected inside and 125 under the kernel at the edge.
    """
    inside = np.array([c[0] for c in counts.values()], np.int64)
    bins = np.array([[c[1]] * NEAR_BINS + [c[2]] * (400 - NEAR_BINS) for c in counts.values()],
                    np.int64)  # fmt: skip
    area = AreaProfile(inside_mm2, np.r_[np.full(NEAR_BINS, near_mm2),
                                         np.full(400 - NEAR_BINS, 0.01)], 0.0)  # fmt: skip
    return Profiles("plaques", group, level, unit, list(counts), np.arange(401) * 0.5, inside,
                    bins, np.zeros(len(counts), np.int64), area, [unit])  # fmt: skip


OTHER = (1000, 100, 100)  # an evenly spread feature that makes up most of the cells
RAISED = (200, 20, 10)  # twice as dense inside and next to the structures
ZERO = (0, 0, 12)  # only far from the structures
ABSENT = (0, 0, 0)


def _summary(*regions, samples=()):
    """The summary table of some regions, with 50 expected items needed (the default)."""
    donors = [relative_curves(r, 5.0, 50.0) for r in regions]
    return summary_table(combine_donors(donors),
                         with_samples=[relative_curves(s, 5.0, 50.0) for s in samples])  # fmt: skip


def _row(summary, feature="a", unit="all"):
    """One row of the summary as a Series."""
    rows = summary[(summary["unit"] == unit) & (summary["feature"] == feature)]
    assert len(rows) == 1
    return rows.iloc[0]


def test_donors_without_cells_near_structures_are_not_hidden():
    """Two of three donors have no cells of a cluster near structures, the third is raised.

    The averages over donors are NaN, and the counts and note name the two zero donors.
    """
    row = _row(_summary(_region("D1", {"a": RAISED, "other": OTHER}),
                        _region("D2", {"a": ZERO, "other": OTHER}),
                        _region("D3", {"a": ZERO, "other": OTHER})))  # fmt: skip
    assert np.isnan(row["log2_share_inside"]) and np.isnan(row["log2_density_inside"])
    assert np.isnan(row["log2_share_edge"]) and np.isnan(row["log2_density_edge"])
    assert row["n_higher"] == 1 and row["n_lower"] == 2
    assert row["n_units"] == 3 and row["n_zero_edge"] == 2
    assert row["n_units_inside"] == 3 and row["n_zero_inside"] == 2
    assert row["n_absent"] == 0
    assert row["note"] == (
        "Inside: zero cells of this cluster in 2 of 3 donors with enough tissue (D2, D3); that is "
        "half or more, so averages are NaN. "
        "Edge: zero cells of this cluster in 2 of 3 donors with enough tissue (D2, D3); that is "
        "half or more, so averages are NaN."
    )


def test_one_zero_donor_of_three_keeps_the_average():
    donors = [_region("D1", {"a": RAISED, "other": OTHER}),
              _region("D2", {"a": (150, 15, 10), "other": OTHER}),
              _region("D3", {"a": ZERO, "other": OTHER})]  # fmt: skip
    summary = _summary(*donors)
    row = _row(summary)
    # The averages are those of the two donors with cells: no pseudocount for the third.
    for column in ("log2_share_inside", "log2_share_edge", "log2_density_inside",
                   "log2_density_edge"):  # fmt: skip
        both = [_row(summary, unit=u)[column] for u in ("D1", "D2")]
        assert row[column] == pytest.approx(np.mean(both)) and np.isfinite(row[column])
    edge = [_row(summary, unit=u)["log2_share_edge"] for u in ("D1", "D2")]
    assert [row["log2_share_edge_min"], row["log2_share_edge_max"]] == sorted(edge)
    assert (row["n_units"], row["n_higher"], row["n_lower"], row["n_zero_edge"]) == (3, 2, 1, 1)
    assert (row["n_units_inside"], row["n_zero_inside"]) == (3, 1)
    assert row["note"] == (
        "Inside: zero cells of this cluster in 1 of 3 donors with enough tissue (D3); averages "
        "use only the other 2 and are higher than with all 3. "
        "Edge: zero cells of this cluster in 1 of 3 donors with enough tissue (D3); averages use "
        "only the other 2 and are higher than with all 3."
    )
    # The donor's own row says why its values are NaN.
    own = _row(summary, unit="D3")
    assert np.isnan(own["log2_share_edge"]) and np.isnan(own["log2_share_inside"])
    assert (own["n_units"], own["n_lower"], own["n_zero_edge"]) == (1, 1, 1)
    assert (own["n_units_inside"], own["n_zero_inside"], own["n_absent"]) == (1, 1, 0)
    assert own["note"] == (
        "Inside: enough tissue but zero cells of this cluster, so log2 values are NaN. "
        "Edge: enough tissue but zero cells of this cluster, so log2 values are NaN."
    )


def test_zero_donor_next_to_raised_donors():
    """The others are raised, so the note must not speak of their averages as a depletion."""
    raised = [_region(u, {"a": RAISED, "other": OTHER}) for u in ("D1", "D2", "D3")]
    row = _row(_summary(*raised, _region("D4", {"a": ZERO, "other": OTHER})))
    assert row["log2_share_edge"] > 0 and (row["n_higher"], row["n_lower"]) == (3, 1)
    assert row["note"].endswith(
        "Edge: zero cells of this cluster in 1 of 4 donors with enough tissue (D4); averages use "
        "only the other 3 and are higher than with all 4."
    )
    assert "deplet" not in row["note"]


def test_at_most_five_donors_are_named():
    """More zero or absent donors are only counted."""
    for n, names in ((5, " (Z0, Z1, Z2, Z3, Z4)"), (6, "")):
        for counts, text in ((ZERO, f"zero cells of this cluster in {n} of {n + 1} donors with "
                              f"enough tissue{names};"),
                             (ABSENT, f"anywhere: {n} of {n + 1} donors{names}.")):  # fmt: skip
            others = [_region(f"Z{k}", {"a": counts, "other": OTHER}) for k in range(n)]
            note = _row(_summary(_region("D", {"a": RAISED, "other": OTHER}), *others))["note"]
            assert text in note


def test_every_missing_average_has_its_reason_in_the_note():
    """All combinations of up to five donors, of every status at each place."""
    little = {"inside_mm2": 0.01, "near_mm2": 0.001}
    kinds = [({"a": RAISED, "other": OTHER}, {}),
             ({"a": ZERO, "other": OTHER}, {}),
             ({"a": (0, 20, 10), "other": OTHER}, {}),  # zero inside only
             ({"a": (200, 0, 12), "other": OTHER}, {}),  # zero at the edge only
             ({"a": (0, 0, 12), "other": (0, 0, 120)}, {}),  # no cells of any cluster there
             ({"a": RAISED, "other": OTHER}, little),
             ({"a": RAISED, "other": OTHER}, {"inside_mm2": 0.01}),  # too little inside only
             ({"a": ABSENT, "other": OTHER}, {}),
             ({"other": OTHER}, {})]  # fmt: skip
    # The curves of each donor are computed once; combining them is fast.
    curves = [[relative_curves(_region(f"D{d}", counts, **area), 5.0, 50.0)
               for counts, area in kinds] for d in range(5)]  # fmt: skip
    seen = set()
    for n in range(1, 6):
        for chosen in itertools.combinations_with_replacement(range(len(kinds)), n):
            summary = summary_table(combine_donors([curves[d][k] for d, k in enumerate(chosen)]))
            everyone = summary[(summary["unit"] == "all") & (summary["feature"] == "a")]
            if everyone.empty:  # no donor has the cluster in its list
                continue
            row = everyone.iloc[0]
            places = dict(re.findall(r"(Inside|Edge): (.*?)\.(?: |$)", row["note"]))
            all_absent = row["n_absent"] == n
            for place, units, zero in (("Inside", "n_units_inside", "n_zero_inside"),
                                       ("Edge", "n_units", "n_zero_edge")):  # fmt: skip
                name = place.lower()
                missing = np.isnan([row[f"log2_density_{name}"], row[f"log2_share_{name}"]])
                assert missing[0] == missing[1]
                text = places.get(place, "")
                assert (zero_text := "zero cells" in text) == (row[zero] > 0), row["note"]
                if all_absent:
                    assert missing[0] and row["note"].endswith("so averages are NaN.")
                    seen.add("absent")
                    continue
                assert missing[0] == ("so averages are NaN" in text), (chosen, row["note"])
                values = row[units] - row[zero]
                if not missing[0]:
                    assert ("averages use only the other" in text) == zero_text
                elif row[units] == 0:
                    assert "too little tissue in every donor" in text
                    seen.add("tissue")
                elif 2 * row[zero] >= row[units]:
                    assert "that is half or more" in text
                    seen.add("half")
                else:
                    assert place == "Edge" and 2 * values < n
                    assert f"only {values} of all {n} donors with a value" in text
                    seen.add("few")
            if row["n_absent"] == 0 and not places:
                assert row["note"] == ""
    assert seen == {"absent", "tissue", "half", "few"}


def test_half_of_the_donors_zero_gives_nan_and_leaves_the_top_genes():
    donors = [_region("D1", {"a": RAISED, "other": OTHER}),
              _region("D2", {"a": ZERO, "other": OTHER})]  # fmt: skip
    summary = _summary(*donors)
    row = _row(summary)
    assert np.isnan(row["log2_share_inside"]) and np.isnan(row["log2_share_edge"])
    assert (row["n_units"], row["n_higher"], row["n_lower"], row["n_zero_edge"]) == (2, 1, 1, 1)
    assert row["note"].startswith("Inside: zero cells of this cluster in 1 of 2 donors")
    assert row["note"].count("half or more, so averages are NaN") == 2
    # The curve for all donors follows the same rule, so the figures have no value there
    # either; the feature is not picked.
    combined = combine_donors([relative_curves(d, 5.0, 50.0) for d in donors])
    assert np.isnan(combined.log2_share[0, 0])
    higher, lower = top_features(summary, 5)
    assert "a" not in [*higher, *lower]


def test_too_little_tissue_is_not_zero():
    little = {"inside_mm2": 0.01, "near_mm2": 0.001}  # about 10 cells expected at each place
    donors = [_region("D1", {"a": RAISED, "other": OTHER}),
              _region("D2", {"a": ZERO, "other": OTHER}, **little)]  # fmt: skip
    summary = _summary(*donors)
    row = _row(summary)
    # As before: D2 says nothing, the averages are D1's, and nothing needs explaining.
    assert row["log2_share_inside"] == _row(summary, unit="D1")["log2_share_inside"]
    assert (row["n_units"], row["n_lower"], row["n_zero_edge"], row["n_absent"]) == (1, 0, 0, 0)
    assert (row["n_units_inside"], row["n_zero_inside"], row["note"]) == (1, 0, "")
    own = _row(summary, unit="D2")
    assert np.isnan(own["log2_share_inside"]) and own["n_units"] == 0 == own["n_units_inside"]
    assert own["n_zero_edge"] == 0 == own["n_zero_inside"] and own["n_lower"] == 0
    assert own["note"] == (
        "Inside: too little tissue (fewer cells of this cluster expected than min_expected), so "
        "log2 values are NaN. "
        "Edge: too little tissue (fewer cells of this cluster expected than min_expected), so "
        "log2 values are NaN."
    )
    nobody = _row(_summary(donors[1]))
    assert np.isnan(nobody["log2_share_edge"]) and nobody["n_units"] == 0
    assert nobody["note"] == (
        "Inside: too little tissue in every donor with cells of this cluster (fewer expected than "
        "min_expected), so averages are NaN. "
        "Edge: too little tissue in every donor with cells of this cluster (fewer expected than "
        "min_expected), so averages are NaN."
    )


def test_edge_average_missing_because_few_donors_have_a_value():
    """Fewer than half of all donors have a value at the edge: the note gives that reason."""
    little = {"inside_mm2": 0.01, "near_mm2": 0.001}
    good = _region("D1", {"a": RAISED, "other": OTHER})
    poor = [_region(u, {"a": ZERO, "other": OTHER}, **little) for u in ("D2", "D3")]
    row = _row(_summary(good, *poor))
    assert np.isfinite(row["log2_share_inside"]) and np.isnan(row["log2_share_edge"])
    assert row["note"] == (
        "Edge: only 1 of all 3 donors with a value (at least half needed), so averages are NaN."
    )
    # With a zero donor as well, but not half: 2 of 6 have a value, 1 is zero, 1 is absent.
    row = _row(_summary(good, _region("D4", {"a": RAISED, "other": OTHER}), *poor,
                        _region("D5", {"a": ZERO, "other": OTHER}),
                        _region("D6", {"a": ABSENT, "other": OTHER})))  # fmt: skip
    assert np.isfinite(row["log2_share_inside"]) and np.isnan(row["log2_share_edge"])
    assert (row["n_units"], row["n_zero_edge"], row["n_absent"]) == (3, 1, 1)
    assert row["note"] == (
        "Inside: zero cells of this cluster in 1 of 3 donors with enough tissue (D5); averages "
        "use only the other 2 and are higher than with all 3. "
        "Edge: zero cells of this cluster in 1 of 3 donors with enough tissue (D5); only 2 of all "
        "6 donors with a value (at least half needed), so averages are NaN. "
        "No cells of this cluster anywhere: 1 of 6 donors (D6)."
    )


@pytest.mark.parametrize("missing", [False, True])
def test_absent_donor_is_neither_lower_nor_zero(missing):
    """No cells anywhere, or no such feature in the donor's list: nothing about distance."""
    third = {"other": OTHER} if missing else {"a": ABSENT, "other": OTHER}
    summary = _summary(_region("D1", {"a": RAISED, "other": OTHER}),
                       _region("D2", {"a": RAISED, "other": OTHER}),
                       _region("D3", third))  # fmt: skip
    row = _row(summary)
    assert row["log2_share_edge"] == pytest.approx(_row(summary, unit="D1")["log2_share_edge"])
    assert (row["n_absent"], row["n_units"], row["n_units_inside"]) == (1, 2, 2)
    assert (row["n_lower"], row["n_zero_edge"], row["n_zero_inside"]) == (0, 0, 0)
    assert row["note"] == "No cells of this cluster anywhere: 1 of 3 donors (D3)."
    own = summary[(summary["unit"] == "D3") & (summary["feature"] == "a")]
    assert len(own) == (0 if missing else 1)
    if not missing:
        assert own["n_absent"].item() == 1 and own["n_units"].item() == 0
        assert own["note"].item() == "No cells of this cluster anywhere, so log2 values are NaN."


def test_feature_absent_from_every_donor():
    row = _row(_summary(_region("D1", {"a": ABSENT, "other": OTHER})))
    assert row["n_absent"] == 1 and row["n_units"] == 0 and np.isnan(row["log2_share_edge"])
    assert row["note"] == ("No cells of this cluster anywhere: 1 of 1 donor (D1), so averages are "
                           "NaN.")  # fmt: skip


def test_zero_at_one_place_only():
    inside_only = {"a": (0, 20, 10), "other": OTHER}
    edge_only = {"a": (200, 0, 12), "other": OTHER}
    summary = _summary(_region("D1", inside_only), _region("D2", {"a": RAISED, "other": OTHER}))
    row = _row(summary)
    assert np.isnan(row["log2_share_inside"]) and np.isfinite(row["log2_share_edge"])
    assert (row["n_zero_inside"], row["n_zero_edge"], row["n_lower"]) == (1, 0, 0)
    assert row["note"].startswith("Inside: zero cells of this cluster in 1 of 2 donors")
    assert "Edge" not in row["note"] and "Edge" not in _row(summary, unit="D1")["note"]
    summary = _summary(_region("D1", edge_only), _region("D2", {"a": RAISED, "other": OTHER}))
    row = _row(summary)
    assert np.isfinite(row["log2_share_inside"]) and np.isnan(row["log2_share_edge"])
    assert (row["n_zero_inside"], row["n_zero_edge"], row["n_lower"]) == (0, 1, 1)
    assert row["note"].startswith("Edge: zero cells of this cluster in 1 of 2 donors")
    assert "Inside" not in row["note"] and "Inside" not in _row(summary, unit="D1")["note"]


def test_the_same_numbers_from_other_donors_are_described_per_place():
    """One zero donor of three at each place, but not the same one."""
    note = _row(_summary(_region("D1", {"a": (0, 20, 10), "other": OTHER}),
                         _region("D2", {"a": (200, 0, 12), "other": OTHER}),
                         _region("D3", {"a": RAISED, "other": OTHER})))["note"]  # fmt: skip
    assert "Inside: zero cells of this cluster in 1 of 3 donors with enough tissue (D1)" in note
    assert "Edge: zero cells of this cluster in 1 of 3 donors with enough tissue (D2)" in note


def test_no_cells_of_any_feature_at_the_edge():
    """Without any cell at the edge there is no share: zero, but not lower."""
    empty = {"a": (200, 0, 12), "other": (1000, 0, 120)}
    summary = _summary(_region("D1", empty), _region("D2", {"a": RAISED, "other": OTHER}),
                       _region("D3", {"a": RAISED, "other": OTHER}))  # fmt: skip
    row = _row(summary)
    assert (row["n_units"], row["n_zero_edge"], row["n_lower"], row["n_higher"]) == (3, 1, 0, 2)
    assert row["note"] == (
        "Edge: zero cells of this cluster in 1 of 3 donors with enough tissue (D1); averages use "
        "only the other 2; no cells of any cluster there in 1 of 3 (D1), so no share to compare."
    )
    own = _row(summary, unit="D1")
    assert (own["n_zero_edge"], own["n_lower"]) == (1, 0)
    assert own["note"] == ("Edge: enough tissue but no cells of any cluster there, so no share to "
                           "compare and log2 values are NaN.")  # fmt: skip
    # Next to a donor that is lower, the averages are higher than with both.
    row = _row(_summary(_region("D1", empty), _region("D2", {"a": ZERO, "other": OTHER}),
                        *(_region(u, {"a": RAISED, "other": OTHER})
                          for u in ("D3", "D4", "D5"))))  # fmt: skip
    assert (row["n_units"], row["n_zero_edge"], row["n_lower"], row["n_higher"]) == (5, 2, 1, 3)
    assert row["note"].endswith(
        "Edge: zero cells of this cluster in 2 of 5 donors with enough tissue (D1, D2); averages "
        "use only the other 3 and are higher than with all 5; no cells of any cluster there in 1 "
        "of 5 (D1), so no share to compare."
    )


def test_single_zero_donor():
    row = _row(_summary(_region("D1", {"a": ZERO, "other": OTHER})))
    assert np.isnan(row["log2_share_inside"]) and np.isnan(row["log2_share_edge"])
    assert (row["n_units"], row["n_lower"], row["n_zero_edge"], row["n_zero_inside"]) == (1,) * 4
    assert row["note"] == (
        "Inside: zero cells of this cluster in 1 of 1 donor with enough tissue (D1); that is half "
        "or more, so averages are NaN. "
        "Edge: zero cells of this cluster in 1 of 1 donor with enough tissue (D1); that is half "
        "or more, so averages are NaN."
    )


def test_donor_with_several_samples():
    """One section of a donor is zero, the donor as a whole is not."""
    parts = [_region("s1", {"a": RAISED, "other": OTHER}, level="sample"),
             _region("s2", {"a": ZERO, "other": OTHER}, level="sample")]  # fmt: skip
    summary = _summary(add_profiles(parts, "D1"), samples=parts)
    s2, donor, row = (_row(summary, unit=u) for u in ("s2", "D1", "all"))
    assert s2["level"] == "sample" and (s2["n_zero_edge"], s2["n_zero_inside"]) == (1, 1)
    assert s2["note"].startswith("Inside: enough tissue but zero cells of this cluster")
    assert (donor["n_units"], donor["n_zero_edge"], donor["note"]) == (1, 0, "")
    assert (row["n_units"], row["n_zero_edge"], row["note"]) == (1, 0, "")


def test_genes_are_described_as_transcripts():
    summary = _summary(_region("D1", {"a": RAISED, "other": OTHER}, "transcripts"),
                       _region("D2", {"a": ZERO, "other": OTHER}, "transcripts"),
                       _region("D3", {"other": OTHER}, "transcripts"))  # fmt: skip
    note = _row(summary)["note"]
    assert "zero transcripts of this gene in 1 of 2 donors with enough tissue (D2)" in note
    assert "cluster" not in note and "cells" not in note
    assert note.endswith("No transcripts of this gene anywhere, or not measured: 1 of 3 donors "
                         "(D3).")  # fmt: skip
    assert "zero transcripts of this gene" in _row(summary, unit="D2")["note"]


def test_nothing_to_explain_without_zeros():
    """Numbers as before the zero columns, and no notes."""
    donors = [_region("D1", {"a": RAISED, "other": OTHER}),
              _region("D2", {"a": (60, 6, 10), "other": OTHER})]  # fmt: skip
    summary = _summary(*donors)
    assert (summary["note"] == "").all() and zero_donors_message(summary) is None
    assert (summary[["n_zero_edge", "n_zero_inside", "n_absent"]] == 0).all(axis=None)
    curves = [relative_curves(d, 5.0, 50.0) for d in donors]
    row = _row(summary)
    for column, values in {
        "log2_density_inside": [c.density_inside[0] for c in curves],
        "log2_share_inside": [c.share_inside[0] for c in curves],
        "log2_density_edge": [c.density[0, 0] for c in curves],
        "log2_share_edge": [c.share[0, 0] for c in curves],
    }.items():
        assert row[column] == pytest.approx(np.mean(np.log2(values)))
    assert (row["n_units"], row["n_higher"], row["n_lower"], row["n_units_inside"]) == (2, 1, 1, 2)


def test_message_about_zero_donors():
    """One message per structure and group, with clusters by name and a few genes."""
    other = {"other": OTHER}
    summary = _summary(_region("D1", {"a": RAISED, "b": RAISED} | other),
                       _region("D2", {"a": ZERO, "b": RAISED} | other))  # fmt: skip
    message = zero_donors_message(summary)
    assert message == (
        "plaques, rna:leiden: 1 of 3 clusters (a) has no cells inside the structures, or none at "
        "their edge, in at least one donor, although there is enough tissue. That is a sign of "
        "depletion, not missing data, unless the donor has no cells of any cluster there (the "
        "note then says so). The log2 averages leave such donors out, so they are higher "
        "than they would be with them, or NaN when half or more of the donors with enough tissue "
        "are zero. See the column note in tables/proximity_summary.csv"
    )
    genes = [f"g{k}" for k in range(8)]
    summary = _summary(_region("D1", dict.fromkeys(genes, RAISED) | other, "transcripts"),
                       _region("D2", dict.fromkeys(genes, ZERO) | other,
                               "transcripts"))  # fmt: skip
    message = zero_donors_message(summary)
    assert "8 of 9 genes (for example g0, g1, g2) have no transcripts inside" in message
    assert (
        "not missing data, unless the donor has no transcripts of any gene there (the note then "
        "says so). The log2"
    ) in message
    assert "g3" not in message


# ---- The same rule in the averages over donors that the figures show -----------------------

#: Tissue areas that expect about 10 items at each place at 1000 per mm²: below the 50 needed.
LITTLE = {"inside_mm2": 0.01, "near_mm2": 0.001}


def _combined(*regions):
    """The combined curves of some regions, with 50 expected items needed (the default)."""
    return combine_donors([relative_curves(r, 5.0, 50.0) for r in regions])


def _with_bins(region, start_um, stop_um, count, feature=0):
    """A region with another count per 0.5 µm bin of one feature between two distances."""
    bins = region.bins.copy()
    bins[feature, int(start_um * 2):int(stop_um * 2)] = count  # fmt: skip
    return replace(region, bins=bins)


def _figure(monkeypatch, plot, *args):
    """The figure a plot function draws, caught before it is saved and closed."""
    figures = []
    monkeypatch.setattr(plots, "save", lambda fig, folder, name: figures.append(fig))
    plot(*args)
    (fig,) = figures
    plt.close(fig)  # out of pyplot's list; the object keeps its artists
    return fig


def _heatmap(monkeypatch, combined, genes):
    """The values drawn in the heatmap: the inside column, and genes by distances (log2)."""
    fig = _figure(monkeypatch, plots.plot_gene_heatmap, combined, genes, [], 200.0, Path())
    inside, curves = (np.ma.filled(ax.images[0].get_array().astype(float), np.nan)
                      for ax in fig.axes[:2])  # fmt: skip
    return inside[:, 0], curves


def _average_lines(monkeypatch, combined):
    """The thick line of every panel of the cluster figure, features by distances (log2)."""
    counts = dict.fromkeys(combined.features, 1)
    fig = _figure(monkeypatch, plots.plot_cluster_profiles, combined, "", 200.0, Path(), counts)
    lines = [[line for line in ax.lines if line.get_color() == plots.TEXT_PRIMARY]
             for ax in fig.axes[: len(combined.features)]]  # fmt: skip
    assert all(len(found) == 1 for found in lines)
    return np.stack([found[0].get_ydata() for found in lines])


def _clipped(values):
    """Values as drawn: the color scale and the y axis end at 1/8 and 8."""
    return np.clip(np.asarray(values, float), -plots.LOG2_LIMIT, plots.LOG2_LIMIT)


def test_heatmap_is_blank_inside_when_two_of_three_donors_are_zero(monkeypatch):
    """Two of three donors have no transcripts of a gene inside the structures.

    The third donor, with the gene raised there, must not make the heatmap show it as raised:
    the cell inside is blank, while a gene without zero donors is drawn.
    """
    combined = _combined(_region("D1", {"a": RAISED, "other": OTHER}, "transcripts"),
                         _region("D2", {"a": ZERO, "other": OTHER}, "transcripts"),
                         _region("D3", {"a": ZERO, "other": OTHER}, "transcripts"))  # fmt: skip
    inside, _ = _heatmap(monkeypatch, combined, ["a", "other"])
    assert np.isnan(_row(summary_table(combined))["log2_share_inside"])
    assert np.isnan(inside[0]), f"drawn as log2 = {inside[0]:+.2f}"
    assert np.isfinite(inside[1])


def test_average_starts_where_fewer_than_half_of_the_donors_are_zero(monkeypatch):
    """One of two donors is zero at the edge: no value there, and both donors further out."""
    combined = _combined(_region("D1", {"a": RAISED, "other": OTHER}),
                         _region("D2", {"a": ZERO, "other": OTHER}))  # fmt: skip
    first, second = (c.density[0] for c in combined.donors)
    zero = second == 0
    assert zero[0] and not zero[-1] and np.isfinite(first).all()
    assert np.isnan(combined.log2_density[0, zero]).all()
    assert np.isnan(combined.log2_share[0, zero]).all()
    assert (combined.n_units[0, zero] == 0).all()
    # A distance without an average does not choose the donors: from where D2 has cells, the
    # line is the mean of both, not D1 alone.
    both = np.mean([np.log2(first[~zero]), np.log2(second[~zero])], axis=0)
    np.testing.assert_allclose(combined.log2_density[0, ~zero], both)
    assert (combined.n_units[0, ~zero] == 2).all()
    table = curve_table(combined, 200.0)
    rows = table[(table["level"] == "all donors") & (table["feature"] == "a")]
    assert np.isnan(rows["relative_share"].iloc[0]) and rows["n_units"].iloc[0] == 0
    assert rows["relative_share"].iloc[-1] > 0 and rows["n_units"].iloc[-1] == 2
    # The figures draw these values.
    line = _average_lines(monkeypatch, combined)[0]
    np.testing.assert_array_equal(line, _clipped(combined.log2_density[0]))
    _, curves = _heatmap(monkeypatch, combined, ["a"])
    np.testing.assert_array_equal(curves[0], _clipped(combined.log2_share[0]))


def test_average_has_a_gap_where_half_of_the_donors_are_zero_further_out():
    """Donors with too little tissue at the edge are not in the line, but count where zero."""
    near = [_region(u, {"a": RAISED, "other": OTHER}) for u in ("D1", "D2")]
    far = [_with_bins(_region(u, {"a": (0, 1, 12), "other": OTHER}, **LITTLE), 60, 140, 0)
           for u in ("D3", "D4")]  # fmt: skip
    combined = _combined(*near, *far)
    x = combined.distance_um
    zero = combined.donors[2].density[0] == 0
    assert np.isnan(combined.donors[2].density[0, 0]) and zero[(x > 80) & (x < 120)].all()
    assert np.isnan(combined.log2_density[0, zero]).all()
    assert (combined.n_units[0, zero] == 0).all()
    # On both sides of the gap the line is that of D1 and D2, as chosen at the edge.
    both = np.mean([np.log2(c.density[0]) for c in combined.donors[:2]], axis=0)
    np.testing.assert_allclose(combined.log2_density[0, ~zero], both[~zero])
    assert (combined.n_units[0, ~zero] == 2).all()


def test_all_cells_line_follows_the_rule_too(monkeypatch):
    """The dashed line is an average over donors as well: one of two has no cells at all."""
    combined = _combined(_region("D1", {"a": RAISED, "other": OTHER}),
                         _region("D2", {"a": ZERO, "other": (0, 0, 120)}))  # fmt: skip
    fig = _figure(monkeypatch, plots.plot_cluster_profiles, combined, "", 200.0, Path(), {})
    (dashed,) = [line for line in fig.axes[0].lines if line.get_linestyle() == "--"]
    zero = combined.donors[1].density_all == 0
    assert zero[0]
    np.testing.assert_array_equal(np.isnan(dashed.get_ydata()), zero)


def test_figures_leave_out_donors_with_too_little_tissue_or_without_the_gene(monkeypatch):
    """Such donors say nothing: they do not count among the donors with enough tissue."""
    raised = _region("D1", {"a": RAISED, "other": OTHER})
    zero = _region("D2", {"a": ZERO, "other": OTHER})
    little = _region("D3", {"a": ZERO, "other": OTHER}, **LITTLE)
    lacking = _region("D4", {"other": OTHER})  # not in the donor's panel
    own = np.log2(relative_curves(raised, 5.0, 50.0).share_inside[0])
    for nothing_to_say in (little, lacking):
        combined = _combined(raised, nothing_to_say)
        inside, curves = _heatmap(monkeypatch, combined, ["a"])
        assert inside[0] == pytest.approx(own) and np.isfinite(curves[0, 0])
        # One of the two donors that count is zero: half, although it is one of three.
        inside, curves = _heatmap(monkeypatch, _combined(raised, zero, nothing_to_say), ["a"])
        assert np.isnan(inside[0]) and np.isnan(curves[0, 0])


def test_figures_without_zero_donors_are_plain_means(monkeypatch):
    donors = [_region("D1", {"a": RAISED, "other": OTHER}),
              _region("D2", {"a": (60, 6, 10), "other": OTHER})]  # fmt: skip
    for chosen in (donors, donors[:1]):  # two donors, and a single one
        combined = _combined(*chosen)
        inside, curves = _heatmap(monkeypatch, combined, ["a", "other"])
        for drawn, measure in ((inside, "share_inside"), (curves, "share"),
                               (_average_lines(monkeypatch, combined), "density")):  # fmt: skip
            own = [np.log2(getattr(c, measure)) for c in combined.donors]
            np.testing.assert_allclose(drawn, np.mean(own, axis=0))


def test_single_zero_donor_is_blank_in_the_figures(monkeypatch):
    combined = _combined(_region("D1", {"a": ZERO, "other": OTHER}))
    inside, curves = _heatmap(monkeypatch, combined, ["a", "other"])
    assert np.isnan(inside[0]) and np.isnan(curves[0, 0]) and np.isfinite(curves[0, -1])
    assert np.isfinite(inside[1]) and np.isfinite(curves[1]).all()


def test_blank_cells_do_not_look_like_no_difference(monkeypatch):
    """Blank cells are hatched, with a legend; without blank cells there is no legend."""
    raised = _region("D1", {"a": RAISED, "other": OTHER})
    zero = _region("D2", {"a": ZERO, "other": OTHER})
    for donors, n_legends in (((raised, zero), 1), ((raised,), 0)):
        fig = _figure(monkeypatch, plots.plot_gene_heatmap, _combined(*donors), ["a"], [], 200.0,
                      Path())  # fmt: skip
        assert len(fig.legends) == n_legends
        for ax in fig.axes[:2]:
            assert ax.patch.get_hatch()
            # Missing values are transparent, so that the hatched background shows.
            assert ax.images[0].get_cmap()(np.ma.masked)[3] == 0


@pytest.mark.parametrize("place", ["inside", "main part"])
def test_blank_cells_in_one_part_of_the_heatmap_have_a_legend(monkeypatch, place):
    zero = (0, 20, 10) if place == "inside" else (200, 0, 12)
    combined = _combined(_region("D1", {"a": RAISED, "other": OTHER}),
                         _region("D2", {"a": zero, "other": OTHER}))  # fmt: skip
    inside, curves = _heatmap(monkeypatch, combined, ["a"])
    assert np.isnan(inside).any() == (place == "inside")
    assert np.isnan(curves).any() == (place == "main part")
    fig = _figure(monkeypatch, plots.plot_gene_heatmap, combined, ["a"], [], 200.0, Path())
    assert [t.get_text() for legend in fig.legends for t in legend.get_texts()] == [
        "no average over donors"]  # fmt: skip


def test_cluster_without_counted_cells_is_not_shown_as_empty(monkeypatch):
    """Its cells lie outside the tissue the curves cover; it is not a cluster of 0 cells."""
    region = _region("D1", {"a": RAISED, "other": OTHER})
    combined = combine_donors([relative_curves(region, 5.0, 50.0)])
    counts = {combined.features[0]: 1234, combined.features[1]: 0}
    fig = _figure(monkeypatch, plots.plot_cluster_profiles, combined, "", 200.0, Path(), counts)
    titles = [ax.get_title(loc="left") for ax in fig.axes[:2]]
    assert titles[0].endswith("(1,234 cells)") and titles[1].endswith("(no cells counted)")


def test_panel_without_an_average_says_why(monkeypatch):
    """No average although a donor has a curve, no curve at all, and nothing to say."""
    combined = _combined(_region("D1", {"a": RAISED, "rare": (1, 0, 0), "other": OTHER}),
                         _region("D2", {"a": ZERO, "rare": (1, 0, 0), "other": OTHER}))  # fmt: skip
    # Up to 5 µm, D2 has no cells of a: half of the donors, so the panel has no average.
    fig = _figure(monkeypatch, plots.plot_cluster_profiles, combined, "", 5.0, Path(), {})
    assert [[t.get_text() for t in ax.texts] for ax in fig.axes[:3]] == [
        ["too few donors with a value"], ["too few for a curve"], []]  # fmt: skip


def test_n_units_counts_the_donors_behind_the_share():
    """Not those behind the density, when a donor has a density but no share."""
    donors = [relative_curves(_region(u, {"a": RAISED, "other": OTHER}), 5.0, 50.0)
              for u in ("D1", "D2", "D3")]  # fmt: skip
    # Set by hand: curves computed from counts have a share wherever the density is above 0.
    donors[2] = replace(donors[2], share=np.full_like(donors[2].share, np.nan))
    table = curve_table(combine_donors(donors), 200.0)
    assert set(table.loc[table["level"] == "all donors", "n_units"]) == {2}


def test_figures_agree_with_the_summary_on_random_donors(monkeypatch):
    """Heatmap, lines and table give one answer, whatever mix of donors there is."""
    rng = np.random.default_rng(7)
    seen_blank = seen_value = 0
    for _ in range(25):
        regions = []
        for d in range(rng.integers(1, 10)):
            counts = {f"g{k}": (int(rng.choice([0, 0, 30, 200])), int(rng.choice([0, 0, 3, 20])),
                                int(rng.choice([0, 5, 12])))
                      for k in range(6) if rng.random() > 0.15}  # fmt: skip
            # Some donors without any items near the structures, or with little tissue there.
            counts["other"] = (0, 0, 120) if rng.random() < 0.1 else OTHER
            region = _region(f"D{d}", counts, **(LITTLE if rng.random() < 0.2 else {}))
            regions.append(_with_bins(region, 60, 140, int(rng.choice([0, 12]))))
        combined = _combined(*regions)
        summary = summary_table(combined)
        table = summary[summary["level"] == "all donors"].set_index("feature")
        table = table.loc[combined.features]
        inside, curves = _heatmap(monkeypatch, combined, combined.features)
        lines = _average_lines(monkeypatch, combined)
        np.testing.assert_array_equal(inside, _clipped(table["log2_share_inside"]))
        np.testing.assert_array_equal(curves[:, 0], _clipped(table["log2_share_edge"]))
        np.testing.assert_array_equal(lines[:, 0], _clipped(table["log2_density_edge"]))
        # The rule at every distance, counted here from the donors' own curves.
        for k, feature in enumerate(combined.features):
            own = [c.density[c.profiles.features.index(feature)] for c in combined.donors
                   if feature in c.profiles.features]  # fmt: skip
            n_zero = sum((d == 0).astype(int) for d in own)
            n_enough = sum(np.isfinite(d).astype(int) for d in own)
            blank = (n_zero > 0) & (2 * n_zero >= n_enough)
            assert np.isnan(lines[k, blank]).all() and np.isnan(curves[k, blank]).all()
            seen_blank += blank.sum()
            seen_value += np.isfinite(lines[k]).sum()
    assert seen_blank > 1000 and seen_value > 1000
