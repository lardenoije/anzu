"""Tests of the inspect step's detection of Xenium Protein channels."""

import json
from types import SimpleNamespace

import pytest

from anzu.inputs import find_xenium_protein_channels
from anzu.io.xenium import read_protein_panel

#: Channel names as 10x writes them in an XOA 4.0 morphology image (synthetic example).
RAW = ["DAPI", "18S", "PD-1", "VISTA"]


def write_panel(folder, names):
    """Write a minimal protein_panel.json with the given short names."""
    targets = [{"short_name": n, "long_name": n} for n in names]
    (folder / "protein_panel.json").write_text(
        json.dumps({"payload": {"panel": {"targets": targets}}}), encoding="utf-8"
    )


def detect(tmp_path, mode, inside=True, panel=True, names=None):
    """Run the detection on stand-ins for the configuration and the inspected inputs."""
    xenium_dir = tmp_path / "outs"
    xenium_dir.mkdir(exist_ok=True)
    if panel:
        write_panel(xenium_dir, ["PD-1", "VISTA"])
    image = (xenium_dir / "morphology_focus" if inside else tmp_path) / "image.ome.tif"
    sample = SimpleNamespace(protein=SimpleNamespace(xenium_protein=mode))
    xenium = SimpleNamespace(path=xenium_dir)
    protein = SimpleNamespace(path=image, raw_channel_names=RAW, channel_names=names or RAW)
    findings = []
    found = find_xenium_protein_channels(
        sample, xenium, protein, lambda *f: findings.append(f), clean_patterns=[]
    )
    return found, findings


def test_read_protein_panel(tmp_path):
    assert read_protein_panel(tmp_path) is None
    write_panel(tmp_path, ["PD-1", "LAG-3"])
    assert read_protein_panel(tmp_path) == ["PD-1", "LAG-3"]


def test_auto_finds_panel_channels_in_an_image_inside_the_xenium_folder(tmp_path):
    found, findings = detect(tmp_path, "auto")
    assert found == ["PD-1", "VISTA"]
    assert findings[0][0] == "info" and "offset of 100" in findings[0][2]


def test_names_are_returned_after_renaming(tmp_path):
    found, _ = detect(tmp_path, "auto", names=["DAPI", "18S", "PD1", "VISTA"])
    assert found == ["PD1", "VISTA"]


@pytest.mark.parametrize(
    ("mode", "inside", "expected"),
    [("auto", False, []), ("on", False, ["PD-1", "VISTA"]), ("off", True, [])],
)
def test_modes(tmp_path, mode, inside, expected):
    found, _ = detect(tmp_path, mode, inside=inside)
    assert found == expected


def test_without_a_panel_nothing_is_treated_as_xenium_protein(tmp_path):
    assert detect(tmp_path, "auto", panel=False) == ([], [])
    found, findings = detect(tmp_path, "on", panel=False)
    assert found == [] and findings[0][0] == "warn"
