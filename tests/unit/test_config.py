from pathlib import Path

import pytest
import yaml

from anzu import config as cfg
from anzu.config import ConfigError, load_config, render_template

MINIMAL = {
    "project": "p",
    "output_dir": "out",
    "samples": [
        {"id": "s1", "transcriptomics": {"path": "x1"}, "protein": {"image": "p1.ome.tif"}},
    ],
}


def write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "anzu.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_minimal_config_gets_defaults_and_resolves_paths(tmp_path):
    c = load_config(write(tmp_path, MINIMAL))
    assert c.output_dir == tmp_path / "out"
    assert c.samples[0].transcriptomics.path == tmp_path / "x1"
    assert c.samples[0].protein.placement == "reference_grid"
    assert c.channels == cfg.ChannelsConfig()
    assert c.qc.ids.centroid_offset_warn_um == 0.5


def test_unknown_key_is_reported_with_its_location(tmp_path):
    data = MINIMAL | {"channels": {"exlude": ["CD3"]}}
    with pytest.raises(ConfigError, match=r"channels\.exlude: unknown setting"):
        load_config(write(tmp_path, data))


def test_missing_required_setting(tmp_path):
    data = {k: v for k, v in MINIMAL.items() if k != "project"}
    with pytest.raises(ConfigError, match="project: required setting is missing"):
        load_config(write(tmp_path, data))


@pytest.mark.parametrize("bad_id", ["a:b", "with space", "", "-start"])
def test_sample_ids_must_be_key_safe(tmp_path, bad_id):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    data["samples"][0]["id"] = bad_id
    with pytest.raises(ConfigError, match=r"samples\.0\.id"):
        load_config(write(tmp_path, data))


def test_duplicate_sample_ids(tmp_path):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    data["samples"].append(data["samples"][0])
    with pytest.raises(ConfigError, match="duplicate sample ids: s1"):
        load_config(write(tmp_path, data))


def test_affine_placement_needs_a_transform(tmp_path):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    data["samples"][0]["protein"]["placement"] = "affine"
    with pytest.raises(ConfigError, match="needs a transform"):
        load_config(write(tmp_path, data))


def test_invalid_regular_expression(tmp_path):
    data = MINIMAL | {"channels": {"clean_patterns": ["("]}}
    with pytest.raises(ConfigError, match="invalid regular expression"):
        load_config(write(tmp_path, data))


def test_output_dir_inside_the_source_repository_is_refused(tmp_path):
    root = cfg.source_repository_root()
    assert root is not None  # tests run from a source checkout
    data = MINIMAL | {"output_dir": str(root / "outputs")}
    with pytest.raises(ConfigError, match="inside the anzu source repository"):
        load_config(write(tmp_path, data))


def test_template_is_valid_and_lists_every_default(tmp_path):
    path = tmp_path / "template.yaml"
    path.write_text(render_template())
    c = load_config(path)
    assert c.channels == cfg.ChannelsConfig()
    assert c.qc == cfg.QcConfig()
    assert c.samples[0].protein == cfg.ProteinConfig(image=c.samples[0].protein.image)
    # Every setting of every section appears in the template text.
    for model in (cfg.ChannelsConfig, cfg.IdsQcConfig, cfg.ProteinConfig, cfg.SampleConfig):
        for name in model.model_fields:
            assert f"{name}:" in render_template(), name


def test_every_setting_has_a_description():
    for model in (cfg.Config, cfg.SampleConfig, cfg.TranscriptomicsConfig, cfg.ProteinConfig,
                  cfg.ChannelsConfig, cfg.IdsQcConfig):  # fmt: skip
        for name, field in model.model_fields.items():
            nested = cfg._section_type(field.annotation) is not None
            assert nested or field.description, f"{model.__name__}.{name}"


def test_protein_is_optional_and_modalities_follow_the_blocks(tmp_path):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    data["samples"].append({"id": "s2", "transcriptomics": {"path": "x2"}})
    c = load_config(write(tmp_path, data))
    assert c.samples[0].modalities == ("rna", "protein")
    assert c.samples[1].modalities == ("rna",) and c.samples[1].protein is None
    assert c.samples[0].has("rna", "protein") and not c.samples[1].has("protein")
    # The frame and the cells come from the transcriptomics data unless set otherwise.
    assert c.samples[1].reference == "transcriptomics" and c.samples[1].cells == "transcriptomics"
    assert c.samples[0].protein.type == "image"


def test_a_sample_needs_a_modality_and_the_source_of_its_cells(tmp_path):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    data["samples"][0] = {"id": "s1"}
    with pytest.raises(ConfigError, match="at least one modality"):
        load_config(write(tmp_path, data))
    # Protein alone needs cell outlines: there is no Xenium segmentation to take them from.
    data["samples"][0] = {"id": "s1", "protein": {"image": "p1.ome.tif"}}
    with pytest.raises(ConfigError, match="needs cell outlines"):
        load_config(write(tmp_path, data))


def test_cells_from_a_file(tmp_path):
    data = yaml.safe_load(yaml.safe_dump(MINIMAL))
    protein = {"image": "p1.ome.tif"}

    def load(**sample):
        data["samples"][0] = {"id": "s1", **sample}
        return load_config(write(tmp_path, data)).samples[0]

    s = load(protein=protein, cells={"polygons": "cells.geojson"})
    assert s.reference == "protein" and s.modalities == ("protein",)
    # Relative paths are resolved against the configuration's folder, like every path.
    assert s.cells.paths == [tmp_path / "cells.geojson"] and s.cells.units == "image_px"
    assert load(protein=protein, cells={"mask": "m.tif", "nucleus_mask": "n.tif"}).cells.mask

    polygons = {"polygons": "cells.geojson"}
    xenium = {"path": "xenium_A"}
    wrong = [
        ({"cells": {}}, "one of the two"),
        ({"cells": {**polygons, "mask": "m.tif"}}, "one of the two"),
        ({"cells": {**polygons, "nucleus_mask": "n.tif"}}, "nucleus_mask goes with mask"),
        ({"cells": {"mask": "m.tif", "units": "um"}}, "always on the image's pixels"),
        ({"cells": {"polygon": "x"}}, r"samples\.0\.cells\.polygon: unknown setting"),
        ({"cells": "qupath"}, r"samples\.0\.cells: Input should be 'transcriptomics'"),
        ({"cells": polygons, "transcriptomics": xenium}, "only for a sample without transcript"),
        ({"reference": "protein", "transcriptomics": xenium}, "reference: protein is only for"),
        ({"cells": polygons, "reference": "transcriptomics"}, "needs a transcriptomics block"),
        ({"cells": polygons, "protein": {**protein, "placement": "affine", "transform": "m.csv"}},
         "itself the reference"),
    ]  # fmt: skip
    for settings, message in wrong:
        with pytest.raises(ConfigError, match=message):
            load(**{"protein": protein, **settings})


def test_configurations_without_the_new_settings_are_stored_as_before(tmp_path):
    # The fingerprints that decide what reruns are made from these values.
    sample = load_config(write(tmp_path, MINIMAL)).model_dump(mode="json")["samples"][0]
    assert sample["reference"] == sample["cells"] == "transcriptomics"


def test_template_shows_the_optional_blocks_as_sections():
    text = render_template()
    assert "    reference: transcriptomics\n" in text and "    cells: transcriptomics\n" in text
    # The other form of cells is there as a commented-out example.
    assert "    # cells:\n" in text and "polygons: /path/to/section_B_cells.geojson" in text
    # The optional protein block is written out with its settings, not as one inline value.
    assert "    protein:\n" in text and "      type: image\n" in text
