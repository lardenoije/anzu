"""Roles of structure objects, curation files and the file for editing.

Synthetic object tables and geometry only.
"""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from shapely.geometry import Point, box

from anzu.config import DEFAULT_FLAG_ACTIONS, StructureSettings
from anzu.structure_curation import (
    STAINED_REGION_CLASS,
    Curation,
    CurationError,
    assign_roles,
    censoring_class,
    censoring_on_mask_grid,
    curation_template,
    mask_polygons,
    outline_class,
    read_curation,
    read_features,
    read_stained_region,
    region_from_features,
    segmentation_id,
    split_outlines,
    write_for_editing,
)
from anzu.structures import mask_grid

DEFAULT = dict(DEFAULT_FLAG_ACTIONS)
#: Actions for a stain where size and shape tell structures from other objects (plaques).
BY_SHAPE = {**DEFAULT, "too_large": "censor", "elongated": "censor", "vessel_like": "censor"}


def _table():
    """Objects 1 to 7: kept, vessel-like, small, large, small and elongated, edge, kept."""
    flags = ["", "vessel_like", "below_min_area", "too_large", "below_min_area;elongated",
             "tissue_edge", ""]  # fmt: skip
    table = pd.DataFrame({
        "label": range(1, 8), "area_um2": [100.0, 900, 10, 5000, 20, 80, 120],
        "flags": flags, "vessel_like": [f == "vessel_like" for f in flags],
    })  # fmt: skip
    table.insert(0, "structure_id", [f"S:plaques_{k}" for k in table["label"]])
    return table


def _roles(table):
    return dict(zip(table["label"], table["role"], strict=True))


def test_default_roles():
    t = assign_roles(_table(), DEFAULT)
    # Only likely artifacts are left out: small ones removed, the one at the edge censors.
    # Vessel-like and large objects are kept, and keep their flags.
    assert list(t["role"]) == ["kept", "kept", "removed", "kept", "removed", "censoring",
                               "kept"]  # fmt: skip
    assert list(t["flags"][[1, 3]]) == ["vessel_like", "too_large"]


def test_roles_by_size_and_shape():
    t = assign_roles(_table(), BY_SHAPE)
    # Kept, vessel-like censors, small removed, large censors, small and elongated removed
    # (the strictest action wins), edge censors, kept.
    assert list(t["role"]) == ["kept", "censoring", "removed", "censoring", "removed",
                               "censoring", "kept"]  # fmt: skip
    assert (t["kept"] == (t["role"] == "kept")).all()
    assert list(t["decision"]) == ["kept", "vessel_like", "below_min_area", "too_large",
                                   "below_min_area;elongated", "tissue_edge", "kept"]  # fmt: skip
    assert (t["curated"] == "").all()
    assert t.attrs["segmentation"] == segmentation_id(_table())


@pytest.mark.parametrize(("mode", "role"), [("keep", "kept"), ("remove", "removed")])
def test_vessel_like_actions(mode, role):
    t = assign_roles(_table(), {**DEFAULT, "vessel_like": mode})
    assert _roles(t)[2] == role
    assert t.loc[1, "decision"] == ("kept" if mode == "keep" else "vessel_like")
    # The flag stays whatever the action, for filtering later.
    assert t.loc[1, "flags"] == "vessel_like"


def test_flag_actions():
    # Small objects censor too: the small and elongated one censors now.
    t = assign_roles(_table(), {**DEFAULT, "below_min_area": "censor"})
    assert {_roles(t)[k] for k in (3, 5)} == {"censoring"}
    # Everything removed.
    t = assign_roles(_table(), dict.fromkeys(DEFAULT, "remove"))
    assert {_roles(t)[k] for k in (2, 3, 4, 5, 6)} == {"removed"}
    # Everything kept: every object is a structure, decisions say kept.
    t = assign_roles(_table(), dict.fromkeys(DEFAULT, "keep"))
    assert set(t["role"]) == {"kept"} and set(t["decision"]) == {"kept"}
    # Elongated kept, small removed: the small and elongated one is removed for its size
    # alone.
    t = assign_roles(_table(), {**BY_SHAPE, "elongated": "keep"})
    assert _roles(t)[5] == "removed" and t.loc[4, "decision"] == "below_min_area"


def test_flag_actions_config():
    # Flags left out keep their default action.
    settings = StructureSettings(flag_actions={"elongated": "censor"})
    assert settings.flag_actions == {**DEFAULT, "elongated": "censor"}
    with pytest.raises(ValidationError):
        StructureSettings(flag_actions={"elongated": "hide"})
    with pytest.raises(ValidationError):
        StructureSettings(flag_actions={"round": "keep"})


def test_curation_overrides_and_preset():
    table = _table()
    sid = segmentation_id(table)
    curation = Curation({"S:plaques_1": "censor", "S:plaques_4": "remove",
                         "S:plaques_3": "keep"}, {sid}, None)  # fmt: skip
    t = assign_roles(table, BY_SHAPE, curation, preset={7: "censoring"})
    roles = _roles(t)
    assert (roles[1], roles[4], roles[3], roles[7]) == ("censoring", "removed", "kept",
                                                         "censoring")  # fmt: skip
    assert t.set_index("label").loc[3, "curated"] == "keep"
    assert t["kept"].sum() == 1  # object 3 (curated); 1 censors now, 7 by its class


def test_curation_for_another_segmentation_is_refused(tmp_path):
    table = _table()
    curation = Curation({"S:plaques_1": "censor"}, {"seg-0123456789ab"}, tmp_path / "c.csv")
    with pytest.raises(CurationError, match="made for segmentation"):
        assign_roles(table, DEFAULT, curation)
    # The fingerprint follows the objects: changing an area changes it.
    other = _table()
    other.loc[0, "area_um2"] = 101.0
    assert segmentation_id(other) != segmentation_id(table)
    unknown = Curation({"S:plaques_99": "remove"}, {segmentation_id(table)}, tmp_path / "c.csv")
    with pytest.raises(CurationError, match="do not exist"):
        assign_roles(_table(), DEFAULT, unknown)


def test_read_curation_and_template(tmp_path):
    t = assign_roles(_table(), DEFAULT)
    template = curation_template(t, t.attrs["segmentation"])
    assert list(template.columns) == ["structure_id", "segmentation", "role", "decision",
                                      "flags", "curated", "area_um2", "centroid_x_um",
                                      "centroid_y_um", "action"]  # fmt: skip
    template.loc[template["structure_id"] == "S:plaques_2", "action"] = "Keep "
    # Rows of another sample are ignored; one file can serve every sample.
    other = template.iloc[:1].assign(structure_id="T:plaques_1", action="remove")
    path = tmp_path / "curation.csv"
    pd.concat([template, other]).to_csv(path, index=False)
    curation = read_curation(path, "S", "plaques")
    assert curation.actions == {"S:plaques_2": "keep"}
    assert curation.segmentation == {t.attrs["segmentation"]}
    applied = assign_roles(_table(), DEFAULT, curation)
    assert _roles(applied)[2] == "kept"
    pd.DataFrame({"structure_id": ["S:plaques_1"], "action": ["censor"]}).to_csv(path)
    with pytest.raises(CurationError, match="segmentation"):
        read_curation(path, "S", "plaques")
    template.loc[0, "action"] = "delete"
    template.to_csv(path, index=False)
    with pytest.raises(CurationError, match="unknown action"):
        read_curation(path, "S", "plaques")


def test_censoring_on_mask_grid():
    pixels = np.zeros((8, 8), bool)
    pixels[2, 3] = True  # center at (3.5, 2.5) seg pixels = (2.975, 2.125) µm at 0.85 µm
    out = censoring_on_mask_grid(pixels, 0.85, (4, 4), 1.7)
    assert np.argwhere(out).tolist() == [[1, 1]]  # 2.975 / 1.7 = 1.75, 2.125 / 1.7 = 1.25


def test_mask_polygons_are_exact():
    mask = np.zeros((6, 6), bool)
    mask[1:3, 1:5] = True
    mask[4, 4] = True
    geometry = mask_polygons(mask, 2.0)
    assert geometry.area == pytest.approx(9 * 4.0)
    assert geometry.bounds == (2.0, 2.0, 10.0, 10.0)


def test_editing_file_round_trip(tmp_path):
    ref_px = 0.2125
    kept = {1: Point(50, 60).buffer(8), 2: Point(120, 40).buffer(5)}
    censoring = {3: box(10, 100, 70, 110)}
    stained = np.zeros((100, 100), bool)
    stained[:, :60] = True  # x below 102 µm on the 1.7 µm grid
    path = write_for_editing(tmp_path / "S_plaques.geojson", "plaques", kept, censoring,
                        {1: "S:plaques_1", 2: "S:plaques_2", 3: "S:plaques_3"}, stained, 1.7,
                        ref_px)  # fmt: skip
    data = json.loads(path.read_text())
    classes = [f["properties"]["classification"]["name"] for f in data["features"]]
    assert classes == ["plaques", "plaques", censoring_class("plaques"), STAINED_REGION_CLASS]
    # QuPath coordinates are reference pixels: 50 µm is 235.3 pixels.
    assert data["features"][0]["geometry"]["coordinates"][0][0][0] == pytest.approx(58 / ref_px)
    # Read back in µm (as QuPath would export it, a bare list of features is accepted too).
    (tmp_path / "list.geojson").write_text(json.dumps(data["features"]))
    features = read_features(tmp_path / "list.geojson", "reference_px", ref_px)
    outlines, preset = split_outlines(features, "plaques")
    assert len(outlines) == 3 and preset == {3: "censoring"}
    assert outlines[0].equals_exact(kept[1], 1e-6)
    region = region_from_features(features)
    assert len(region) == 1 and region[0].area == pytest.approx(60 * 1.7 * 100 * 1.7)
    # The stained region read back onto the mask grid is the one written.
    grid = mask_grid(ref_px, (800, 800), 1.7)
    again = read_stained_region(path, grid, "reference_px", ref_px)
    assert (again == stained).all()


def test_outlines_with_a_class_of_their_own():
    """One foreign class is used; several are an error; anzu's own classes come first."""
    square = box(0, 0, 10, 10)
    own = [(square, "Amyloid plaque"), (square, "Amyloid plaque censoring"),
           (square, STAINED_REGION_CLASS)]  # fmt: skip
    assert outline_class(own, "plaques") == "Amyloid plaque"
    outlines, preset = split_outlines(own, "plaques")
    assert len(outlines) == 2 and preset == {2: "censoring"}
    # The structure's own name (or outlines without a class) wins over other classes.
    assert len(split_outlines([*own, (square, "plaques")], "plaques")[0]) == 1
    assert len(split_outlines([*own, (square, None)], "plaques")[0]) == 1
    # Only a stained region: no structures left, which is allowed (all were deleted).
    assert split_outlines([(square, STAINED_REGION_CLASS)], "plaques") == ([], {})
    with pytest.raises(ValueError, match="Tangle"):
        split_outlines([(square, "Tangle"), (square, "Vessel")], "plaques")
