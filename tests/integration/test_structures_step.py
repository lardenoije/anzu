"""The structures step on synthetic sections with a known unstained strip:
masks of where each structure's stain was acquired (stage 1), the structures (stage 2) and
each cell's distance to them (stage 3), up to the exports.

Masks are coarse (1.7 µm pixels by default), so areas are compared with a tolerance of a
strip two mask pixels wide.
"""

import json
import os
import subprocess

import mudata as md
import numpy as np
import pandas as pd
import pytest
import yaml
from tests.conftest import sample_entry, write_config
from tests.integration.test_m7_commands import _r_packages_available
from typer.testing import CliRunner

from anzu import synthetic
from anzu.cli import app
from anzu.structure_segmentation import read_geojson, read_labels
from anzu.structures import read_masks

runner = CliRunner()

#: Settings for small synthetic sections (about 300 µm across): the defaults are meant for
#: whole sections and would treat every piece of these as too small.
SMALL = {
    "integration": {"n_pcs_rna": 8},
    "qc": {"registration": {"tile_um": 50}},
    "structures": {
        "tissue": {"min_area_um2": 2000, "keep_holes_below_um2": 500},
        "settings": {"plaques": {"min_unstained_um2": 2000}},
    },
}

#: x (µm) from which the synthetic stain was not acquired.
STRIP_X_UM = 220.0

#: Plaques painted into the stain, as (x, y, radius) in µm.
DISKS_UM = [(60, 60, 8), (150, 200, 10)]


@pytest.fixture(scope="module")
def abeta(tmp_path_factory, large_section):
    """A structure image on the Xenium grid: DAPI and Abeta, unstained right of 220 µm."""
    path = tmp_path_factory.mktemp("structures") / "abeta.ome.tif"
    return synthetic.write_structure_image(large_section, path, unstained_from_x_um=STRIP_X_UM,
                                           disks_um=DISKS_UM)  # fmt: skip


@pytest.fixture(scope="module")
def abeta_affine(tmp_path_factory, large_section):
    """The same image binned 2× and placed with a matrix (placement: affine)."""
    path = tmp_path_factory.mktemp("structures") / "abeta_binned.ome.tif"
    return synthetic.write_structure_image(large_section, path, unstained_from_x_um=STRIP_X_UM,
                                           disks_um=DISKS_UM, bin_factor=2)  # fmt: skip


def _rna(sample_id, truth, structures=()):
    """A sample entry with transcriptomics and structures."""
    entry = {"id": sample_id, "transcriptomics": {"path": str(truth.path)}}
    if structures:
        entry["structures"] = list(structures)
    return entry


def test_transcriptomics_and_structures(tmp_path, large_section, xenium_section, abeta):
    # Ready-made outlines: one in the tissue, one across the image's top-left corner.
    vessels = tmp_path / "vessels.geojson"
    squares = [[[100, 100], [120, 100], [120, 120], [100, 120], [100, 100]],
               [[-10, -10], [10, -10], [10, 10], [-10, 10], [-10, -10]]]  # fmt: skip
    vessels.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [q]}}
        for q in squares]}))  # fmt: skip
    plaques = {"name": "plaques", "image": str(abeta.path), "channel": "Abeta",
               "nuclear_channel": "DAPI"}  # fmt: skip
    # The Seurat export runs where R is installed, and always in continuous integration.
    with_r = _r_packages_available() or bool(os.environ.get("ANZU_REQUIRE_R"))
    formats = ["spatialdata", "seurat"] if with_r else ["spatialdata"]
    config = write_config(
        tmp_path / "anzu.yaml",
        [_rna("A", large_section, [plaques, {"name": "vessels", "polygons": str(vessels)}]),
         _rna("B", xenium_section)],
        export={"formats": formats},
        **SMALL,
    )  # fmt: skip
    # A note on the plaque settings, shown in the report.
    data = yaml.safe_load(config.read_text())
    data["structures"]["settings"]["plaques"]["note"] = "Synthetic plaques for the test."
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    out = tmp_path / "out"
    steps = {r["step"]: r for r in json.loads((out / "run.json").read_text())["last_run"]["steps"]}
    assert steps["structures"]["action"] == "ran"
    assert steps["quantify"]["action"] == "not needed"

    # One row per sample and structure name; sample B has no structures.
    regions = pd.read_csv(out / "tables" / "structure_regions.csv")
    rows = regions[["sample_id", "structure", "source"]].values.tolist()
    assert rows == [["A", "plaques", "image"], ["A", "vessels", "polygons"]]
    p = regions.iloc[0]
    # The tissue fills the synthetic image, and the stained region stops at the strip.
    image_mm2 = np.prod(large_section.image_shape) * large_section.pixel_size_um**2 / 1e6
    assert p["tissue_mm2"] == pytest.approx(image_mm2, rel=0.05)
    assert p["stain_split"] and p["dim_level"] < 0.1 and p["censor_mm2"] > 0
    # The structure image's DAPI is the Xenium DAPI: no offset.
    assert p["registration_median_shift_um"] < 0.2
    assert (out / "tables" / "structure_registration_tiles.csv").is_file()
    # Ready-made outlines: no stain, so all tissue counts as stained.
    v = regions.iloc[1]
    assert v["unstained_mm2"] == 0 and np.isnan(v["registration_median_shift_um"])

    masks, pixel_um = read_masks(out / "structures" / "masks" / "A_plaques.ome.tif")
    assert pixel_um == pytest.approx(8 * large_section.pixel_size_um)  # 1.7 µm
    tissue, censor = masks["tissue"], masks["censor"]
    right = (np.arange(tissue.shape[1]) + 0.5) * pixel_um >= STRIP_X_UM
    # The tissue right of the strip's edge censors; left of it only a few pixels do. The DAPI
    # tissue mask (closed over 25 µm) reaches a little past the painted stain along the
    # section's edges: those margins count as unstained but are too thin to censor.
    assert censor[:, right].sum() >= 0.98 * tissue[:, right].sum()
    assert censor[:, ~right].sum() <= 0.01 * tissue[:, ~right].sum()
    # The edge lies at the true boundary, within a mask pixel, in the middle rows.
    middle = censor.shape[0] // 2
    first = np.flatnonzero(censor[middle]).min() * pixel_um
    assert abs(first - STRIP_X_UM) <= pixel_um
    findings = json.loads((out / "results" / "structures.json").read_text())["findings"]
    messages = [f["message"] for f in findings if f["sample"] == "A"]
    assert any("plaques:" in m and "unstained" in m for m in messages)
    assert any(m.startswith("vessels:") and "ready-made outlines" in m for m in messages)
    assert (out / "figures" / "structures_plaques_regions.png").is_file()

    # Stage 2: the two painted disks are the kept plaques, with IDs and outlines.
    objects = pd.read_parquet(out / "tables" / "structures.parquet")
    kept = objects[objects["kept"] & (objects["structure"] == "plaques")]
    assert len(kept) == 2 and p["n_kept"] == 2
    assert kept["structure_id"].str.match(r"^A:plaques_\d+$").all()
    for x, y in [(60, 60), (150, 200)]:
        d = np.hypot(kept["centroid_x_um"] - x, kept["centroid_y_um"] - y)
        assert d.min() < 1
    outlines = read_geojson(out / "structures" / "plaques.geojson")
    assert set(outlines) == set(kept["structure_id"])
    labels, label_um = read_labels(out / "structures" / "masks" / "A_plaques_labels.ome.tif")
    assert label_um == pytest.approx(4 * large_section.pixel_size_um)  # 0.85 µm
    assert set(np.unique(labels)) - {0} == set(kept["label"])
    thresholds = pd.read_csv(out / "tables" / "structure_thresholds.csv")
    assert thresholds.loc[thresholds["used"], "rule"].tolist() == ["triangle"]
    sensitivity = pd.read_csv(out / "tables" / "structure_sensitivity.csv")
    assert set(sensitivity["structure"]) == {"plaques"} and len(sensitivity) == 10
    # The ready-made outlines are kept as they are; the one across the corner is flagged.
    vessel_rows = objects[objects["structure"] == "vessels"].set_index("label")
    assert vessel_rows["kept"].all() and vessel_rows.loc[2, "tissue_fraction"] < 1
    assert v["n_kept"] == 2 and v["n_outside_tissue"] == 1
    assert any(m.startswith("vessels:") and "partly outside the tissue" in m for m in messages)

    # Stage 3: every cell of sample A, once per structure name.
    distances = pd.read_parquet(out / "tables" / "structure_distances.parquet")
    cells_a = pd.read_parquet(out / "tables" / "cells.parquet").query("sample_id == 'A'")
    for name in ("plaques", "vessels"):
        d = distances[distances["structure"] == name].set_index("cell_key")
        assert sorted(d.index) == sorted(cells_a["cell_key"])
        assert regions.set_index("structure").loc[name, "n_cells"] == len(cells_a)
    d = distances[distances["structure"] == "plaques"].merge(cells_a, on="cell_key")
    # The nearest plaque of each cell is the one whose edge is nearest its centroid, except
    # where the two are about equally far (the outline decides there).
    disks = np.array(DISKS_UM, dtype=float)
    xy = d[["centroid_x_um", "centroid_y_um"]].to_numpy()
    to_edge = np.hypot(xy[:, None, 0] - disks[:, 0], xy[:, None, 1] - disks[:, 1]) - disks[:, 2]
    closest = to_edge.argmin(axis=1)
    by_position = kept.sort_values("centroid_y_um")["structure_id"].to_numpy()
    clear = np.abs(to_edge[:, 0] - to_edge[:, 1]) > 10
    assert (d["nearest"].to_numpy() == by_position[closest])[clear].all()
    # The centroid distance is the distance to the segmented plaque's edge (a disk with the
    # plaque's center and area; it comes out wider than the painted one), within a pixel.
    seg = kept.sort_values("centroid_y_um")
    radius = np.sqrt(seg["area_um2"].to_numpy() / np.pi)
    to_seg = (np.hypot(xy[:, None, 0] - seg["centroid_x_um"].to_numpy(),
                       xy[:, None, 1] - seg["centroid_y_um"].to_numpy()) - radius)  # fmt: skip
    expected = np.maximum(to_seg.min(axis=1), 0)
    assert np.abs(d["centroid_dist_um"] - expected).max() < 0.85
    # Right of the strip's edge (two mask pixels of margin) cells are outside the stained
    # region and censored; far left of it, near the plaques, they are not.
    right = d["centroid_x_um"] > STRIP_X_UM + 3.4
    assert (~d.loc[right, "in_stained_region"]).all() and d.loc[right, "censored"].all()
    near = d["centroid_dist_um"] < 30
    assert near.any() and (~d.loc[near, "censored"].astype(bool)).all()
    # The raster route agrees with the polygons within two segmentation pixels.
    assert p["raster_check_p99_um"] < 2 * 0.85 and p["raster_check_n"] > 0
    assert any(m.startswith("plaques: raster check") for m in messages)

    # The distances are in the cell table of the MuData file and the exports; cells of B,
    # which has no structures, have none.
    mdata = md.read_h5mu(out / "anzu.h5mu")
    obs = mdata.obs
    in_a = (obs["sample_id"] == "A").to_numpy()
    assert obs.loc[in_a, "plaques_dist_um"].notna().all()
    assert obs.loc[~in_a, "plaques_dist_um"].isna().all()
    assert obs.loc[~in_a, "vessels_censored"].isna().all()
    assert set(obs.loc[in_a, "plaques_nearest"].dropna()) <= set(kept["structure_id"])
    # The nearest structure's area and flags, and the distance to censoring tissue.
    area = kept.set_index("structure_id")["area_um2"]
    rows = obs.loc[in_a & obs["plaques_nearest"].notna().to_numpy()]
    assert np.allclose(rows["plaques_nearest_area_um2"],
                       area.loc[rows["plaques_nearest"].astype(str)].to_numpy())  # fmt: skip
    assert set(rows["plaques_nearest_flags"].astype(str)) <= {""}  # kept plaques: no flags
    censored = rows["plaques_censored"].astype(bool)
    assert (censored == (rows["plaques_censor_dist_um"] < rows["plaques_centroid_dist_um"])).all()
    import spatialdata as sd

    sdata = sd.read_zarr(out / "anzu_spatialdata.zarr")
    assert sorted(sdata.shapes["A_plaques"].index) == sorted(kept["structure_id"])
    assert len(sdata.shapes["A_vessels"]) == 2 and "B_plaques" not in sdata.shapes
    assert "plaques_dist_um" in sdata.tables["rna"].obs
    if "seurat" in formats:
        check = (
            f"obj <- readRDS('{out / 'anzu_seurat.rds'}'); m <- obj[[]]; "
            "a <- m$sample_id == 'A'; "
            "cat(sum(!is.na(m$plaques_dist_um[a])), sum(is.na(m$plaques_dist_um[!a])), "
            "sum(m$plaques_censored[a], na.rm = TRUE), class(m$plaques_censored))"
        )
        done = subprocess.run(["Rscript", "-e", check], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        n_a, n_b_missing, n_censored, kind = done.stdout.split()
        assert int(n_a) == int(in_a.sum()) and int(n_b_missing) == int((~in_a).sum())
        assert int(n_censored) == int(obs.loc[in_a, "plaques_censored"].sum())
        assert kind == "logical"

    # Stage 4: QC tables, figures and findings.
    histogram = pd.read_csv(out / "tables" / "structure_intensity_histogram.csv")
    assert set(histogram["structure"]) == {"plaques"}  # ready-made outlines have no stain
    assert (histogram["bin_end"] > histogram["bin_start"]).all() and histogram["count"].sum() > 0
    density = pd.read_csv(out / "tables" / "structure_density.csv")
    plaque_bands = density[density["structure"] == "plaques"]
    assert plaque_bands["band"].iloc[0] == "inside" and plaque_bands["band"].iloc[-1] == ">500"
    # The bands count the cells in the stained region that are not censored, once each.
    counted = d["in_stained_region"].astype(bool) & ~d["censored"].astype(bool)
    assert plaque_bands["n_cells"].sum() == counted.sum()
    assert (plaque_bands["area_mm2"] >= 0).all() and plaque_bands["area_mm2"].sum() > 0
    curve = pd.read_csv(out / "tables" / "structure_density_curve.csv")
    assert set(curve["structure"]) == {"plaques", "vessels"}
    assert curve["distance_um"].max() <= 500
    # Two plaques are below the default warning threshold of 10.
    assert any(m.startswith("plaques:") and "only 2 structures kept" in m for m in messages)
    figures = [
        "structures_plaques_intensity", "structures_plaques_objects",
        "structures_plaques_gallery_A", "structures_plaques_cell_distance",
        "structures_plaques_distance_kde", "structures_plaques_density",
        "structures_vessels_density",
    ]  # fmt: skip
    for name in figures:
        assert (out / "figures" / f"{name}.png").is_file(), name

    report = (out / "report.html").read_text()
    assert 'id="structures"' in report and "structures/masks/" in report
    assert "structure_sensitivity.csv" in report and "structure_distances.parquet" in report
    # Figures are embedded in the report (base64): the structures section shows each of the
    # figures above, the vessels' other figures and the mask figures of both names.
    section = report.split('id="structures"')[1].split("</section>")[0]
    assert section.count('<img src="data:image/png;base64,') >= len(figures) + 2
    assert "structure_density.csv" in section
    assert "The line stops where the tissue under the kernel" in section
    # The settings used, with the note.
    assert "Synthetic plaques for the test." in section
    assert "Actions: below_min_area remove, tissue_edge censor" in section
    assert "structures/editing/" in section
    inputs = json.loads((out / "results" / "inputs.json").read_text())
    assert inputs["samples"][0]["structures"]["plaques"]["placement"] == "reference_grid"

    # A structure setting changes: the structures step reruns and replaces the distance
    # columns of anzu.h5mu itself, so the clustering does not rerun; the exports do. With
    # a largest area below the plaques' size, and larger objects removed, no plaque is kept
    # and the plaque distances become missing.
    data = yaml.safe_load(config.read_text())
    data["structures"]["settings"]["plaques"]["max_area_um2"] = 100
    data["structures"]["settings"]["plaques"]["flag_actions"] = {"too_large": "remove"}
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["run", str(config)])
    assert result.exit_code == 0, result.output
    steps = {r["step"]: r for r in json.loads((out / "run.json").read_text())["last_run"]["steps"]}
    assert steps["structures"]["action"] == "ran" and steps["integrate"]["action"] == "skipped"
    assert steps["export-spatialdata"]["action"] == "ran"
    obs = md.read_h5mu(out / "anzu.h5mu").obs
    assert obs["plaques_dist_um"].isna().all()
    assert obs.loc[in_a, "vessels_dist_um"].notna().all()  # the vessels are unchanged
    assert "A_plaques" not in sd.read_zarr(out / "anzu_spatialdata.zarr").shapes


def test_density_bands_that_start_above_zero_give_a_warning(tmp_path, large_section, abeta):
    """The cells nearer than the first edge are left out of the density, and anzu says so."""
    vessels = tmp_path / "vessels.geojson"
    square = [[100, 100], [120, 100], [120, 120], [100, 120], [100, 100]]
    vessels.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "Polygon", "coordinates": [square]}}]}))  # fmt: skip
    config = write_config(
        tmp_path / "anzu.yaml",
        [_rna("A", large_section, [
            {"name": "plaques", "image": str(abeta.path), "channel": "Abeta"},
            {"name": "vessels", "polygons": str(vessels)}])],
        **SMALL,
    )  # fmt: skip
    data = yaml.safe_load(config.read_text())
    data["structures"]["settings"]["plaques"]["density_bands_um"] = [20, 50, 100]
    config.write_text(yaml.safe_dump(data))
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 0, result.output

    out = tmp_path / "out"
    d = pd.read_parquet(out / "tables" / "structure_distances.parquet")
    d = d[(d["structure"] == "plaques") & d["in_stained_region"] & ~d["censored"].astype(bool)]
    left_out = int(d["centroid_dist_um"].between(0, 20, inclusive="neither").sum())
    assert left_out > 0
    findings = json.loads((out / "results" / "structures.json").read_text())["findings"]
    # One warning, for the plaques of sample A; the vessels' bands start at 0.
    (warning,) = [f for f in findings if "density_bands_um" in f["message"]]
    assert warning["level"] == "warn" and warning["sample"] == "A"
    assert warning["message"].startswith("plaques: ")
    assert f"{left_out:,} of {len(d):,} cells" in warning["message"]
    assert "above 0 and below 20 µm" in warning["message"]
    assert f"WARN  structures: {warning['message']}" in result.output
    assert "above 0 and below 20 µm" in (out / "report.html").read_text()
    bands = pd.read_csv(out / "tables" / "structure_density.csv").query("structure == 'plaques'")
    assert bands["n_cells"].sum() == len(d) - left_out


def test_an_affine_structure_image_gives_the_same_regions(tmp_path, large_section, abeta,
                                                         abeta_affine):  # fmt: skip
    def run(structure, name):
        folder = tmp_path / name
        folder.mkdir()
        config = write_config(folder / "anzu.yaml", [_rna("A", large_section, [structure])],
                              **SMALL)  # fmt: skip
        result = runner.invoke(app, ["structures", str(config)])
        assert result.exit_code == 0, result.output
        return pd.read_csv(folder / "out" / "tables" / "structure_regions.csv").iloc[0]

    on_grid = run({"name": "plaques", "image": str(abeta.path), "channel": "Abeta"}, "grid")
    affine = run({"name": "plaques", "image": str(abeta_affine.path), "channel": "Abeta",
                  "placement": "affine", "transform": str(abeta_affine.transform),
                  "nuclear_channel": "DAPI"}, "affine")  # fmt: skip
    # Within two mask pixels of the strip's edge over the section's height.
    height_um = large_section.image_shape[0] * large_section.pixel_size_um
    assert affine["unstained_mm2"] == pytest.approx(on_grid["unstained_mm2"],
                                                    abs=2 * 1.7 * height_um / 1e6)  # fmt: skip
    # The registration check works through the matrix (binning blurs the DAPI a little).
    assert affine["registration_median_shift_um"] < 0.3
    # The same plaques, read through the matrix from pixels twice as large.
    assert affine["n_kept"] == on_grid["n_kept"] == 2
    assert affine["kept_mm2"] == pytest.approx(on_grid["kept_mm2"], rel=0.15)


def test_a_channel_of_the_protein_image(tmp_path, xenium_section, protein_image):
    entry = sample_entry("A", xenium_section, protein_image)
    entry["structures"] = [{"name": "plaques", "channel": "CD45"}]
    config = write_config(tmp_path / "anzu.yaml", [entry], **SMALL)
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 0, result.output
    row = pd.read_csv(tmp_path / "out" / "tables" / "structure_regions.csv").iloc[0]
    # The protein image's registration is checked by qc-registration, not again here.
    assert row["source"] == "protein" and np.isnan(row["registration_median_shift_um"])
    assert row["stained_mm2"] > 0


def test_a_missing_channel_fails_the_inspection(tmp_path, large_section, abeta):
    entry = _rna("A", large_section, [{"name": "plaques", "image": str(abeta.path),
                                       "channel": "Tau"}])  # fmt: skip
    config = write_config(tmp_path / "anzu.yaml", [entry], **SMALL)
    result = runner.invoke(app, ["inspect", str(config)])
    assert result.exit_code == 1
    assert "plaques: channel 'Tau' not found in the structure image" in result.output
    # The structures step leaves the entry out and says why.
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code == 1 and "plaques: left out" in result.output


def test_protein_channel_settings_give_no_warnings_on_a_structure_image(
    tmp_path, large_section, abeta
):
    """Excluding or renaming a protein channel says nothing about the structure image."""
    entry = _rna("A", large_section, [{"name": "plaques", "image": str(abeta.path),
                                       "channel": "Abeta"}])  # fmt: skip
    config = write_config(tmp_path / "anzu.yaml", [entry], **SMALL,
                          channels={"exclude": ["CD20"], "rename": {"CD3": "CD3e"}})  # fmt: skip
    result = runner.invoke(app, ["inspect", str(config)])
    assert result.exit_code == 0, result.output
    assert "CD20" not in result.output and "CD3" not in result.output


def test_curation_round_trip(tmp_path, large_section, abeta):
    """Curate one plaque, then feed anzu's file for editing back as ready-made outlines."""

    def run(structure, name):
        folder = tmp_path / name
        folder.mkdir()
        config = write_config(folder / "anzu.yaml", [_rna("A", large_section, [structure])],
                              **SMALL)  # fmt: skip
        result = runner.invoke(app, ["structures", str(config)])
        assert result.exit_code == 0, result.output
        return folder / "out"

    stain = {"name": "plaques", "image": str(abeta.path), "channel": "Abeta"}
    first = run(stain, "first")
    regions = pd.read_csv(first / "tables" / "structure_regions.csv").iloc[0]
    assert regions["n_kept"] == 2 and regions["censor_mm2"] > 0
    template = pd.read_csv(first / "structures" / "curation" / "A_plaques.csv", dtype=str,
                           keep_default_na=False)  # fmt: skip
    objects = pd.read_parquet(first / "tables" / "structures.parquet")
    assert sorted(template["structure_id"]) == sorted(objects["structure_id"])
    assert (template["segmentation"] == regions["segmentation"]).all()
    assert (template["action"] == "").all()

    # Curation: the plaque at (150, 200) censors instead of being a structure. The template
    # is copied out of the output folder before editing, as the docs say.
    kept = objects[objects["kept"]]
    big = kept.loc[np.hypot(kept["centroid_x_um"] - 150, kept["centroid_y_um"] - 200).idxmin()]
    curated = template.copy()
    curated.loc[curated["structure_id"] == big["structure_id"], "action"] = "censor"
    curation = tmp_path / "curation.csv"
    curated.to_csv(curation, index=False)
    second = run({**stain, "curation": str(curation)}, "curated")
    regions = pd.read_csv(second / "tables" / "structure_regions.csv").iloc[0]
    assert regions["n_kept"] == 1 and regions["n_censoring"] >= 1 and regions["n_curated"] == 1
    assert regions["censoring_structures_mm2"] > 0
    findings = json.loads((second / "results" / "structures.json").read_text())["findings"]
    assert any("curation file applied to 1 objects (1 censor)" in f["message"] for f in findings)
    # Cells near the censoring plaque are censored: it is closer than the remaining one.
    d = pd.read_parquet(second / "tables" / "structure_distances.parquet")
    cells = pd.read_parquet(second.parent.parent / "first" / "out" / "tables"
                            / "structure_distances.parquet")  # fmt: skip
    assert len(d) == len(cells)
    masks, _ = read_masks(second / "structures" / "masks" / "A_plaques.ome.tif")
    assert masks["censoring_structures"].any()
    assert (masks["censor"] >= masks["censoring_structures"]).all()
    assert d["censored"].sum() > cells["censored"].sum()

    # A curation file made for another segmentation (another threshold, say) is refused,
    # since its IDs may name other objects.
    stale = curated.assign(segmentation="seg-000000000000")
    stale.to_csv(tmp_path / "stale.csv", index=False)
    (tmp_path / "stale_run").mkdir()
    config = write_config(tmp_path / "stale_run" / "anzu.yaml",
                          [_rna("A", large_section,
                                [{**stain, "curation": str(tmp_path / "stale.csv")}])],
                          **SMALL)  # fmt: skip
    result = runner.invoke(app, ["structures", str(config)])
    assert result.exit_code != 0 and "another segmentation" not in result.output
    assert "was made for segmentation seg-000000000000" in result.output

    # Round trip of the file for editing (reference pixels, classes, as QuPath reads and
    # writes GeoJSON), read back as
    # ready-made outlines, with the stain for the stained region and the censoring. The
    # censoring plaque keeps its role through its class, and the strip still censors.
    qupath = second / "structures" / "editing" / "A_plaques.geojson"
    third = run({**stain, "polygons": str(qupath), "polygon_units": "reference_px"}, "qupath")
    again = pd.read_csv(third / "tables" / "structure_regions.csv").iloc[0]
    assert again["source"] == "polygons"
    assert again["n_kept"] == 1 and again["n_censoring"] == 1
    assert again["censor_mm2"] == pytest.approx(regions["censor_mm2"])  # the strip, as before
    assert again["stained_mm2"] == pytest.approx(regions["stained_mm2"])
    assert again["kept_mm2"] == pytest.approx(regions["kept_mm2"], rel=0.05)

    # The stained region alone, from the file for editing, with outlines and no stain.
    fourth = run({"name": "plaques", "polygons": str(qupath), "polygon_units": "reference_px",
                  "stained_region": str(qupath)}, "region_file")  # fmt: skip
    region = pd.read_csv(fourth / "tables" / "structure_regions.csv").iloc[0]
    assert bool(region["stained_from_file"])
    assert region["stained_mm2"] == pytest.approx(regions["stained_mm2"], rel=0.01)
    assert region["censor_mm2"] == pytest.approx(regions["censor_mm2"], rel=0.05)
