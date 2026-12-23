"""Shared test fixtures: synthetic datasets generated in code (never real data).

The datasets are written once per test session to pytest's temporary folder, outside the
repository, and reused by every test that needs them.
"""

from pathlib import Path

import pytest

from anzu import synthetic


@pytest.fixture(scope="session")
def xenium_section(tmp_path_factory: pytest.TempPathFactory) -> synthetic.XeniumTruth:
    """A miniature Xenium output folder: 8 × 8 cells, some without a nucleus."""
    layout = synthetic.make_layout(n_rows=8, n_cols=8, fraction_without_nucleus=0.1, seed=1)
    path = tmp_path_factory.mktemp("xenium") / "section_A"
    return synthetic.write_xenium(layout, path, seed=1)


@pytest.fixture(scope="session")
def protein_image(
    xenium_section: synthetic.XeniumTruth, tmp_path_factory: pytest.TempPathFactory
) -> synthetic.ProteinTruth:
    """A protein OME-TIFF on the Xenium grid, without shift, noise or artifacts."""
    path = tmp_path_factory.mktemp("protein") / "protein.ome.tif"
    return synthetic.write_protein_image(xenium_section, path, seed=1)


@pytest.fixture(scope="session")
def second_section(tmp_path_factory: pytest.TempPathFactory) -> synthetic.XeniumTruth:
    """A second section with the same size and ID suffix, so its cell IDs repeat the first's."""
    layout = synthetic.make_layout(n_rows=8, n_cols=8, seed=2)
    path: Path = tmp_path_factory.mktemp("xenium") / "section_B"
    return synthetic.write_xenium(layout, path, seed=2)


@pytest.fixture(scope="session")
def second_protein_image(
    second_section: synthetic.XeniumTruth, tmp_path_factory: pytest.TempPathFactory
) -> synthetic.ProteinTruth:
    """A protein OME-TIFF for the second section."""
    path = tmp_path_factory.mktemp("protein") / "protein_B.ome.tif"
    return synthetic.write_protein_image(second_section, path, seed=2)


def write_config(path: Path, samples: list[dict], **extra) -> Path:
    """Write a YAML configuration for tests, with outputs next to it (outside the repo)."""
    import yaml

    data = {"project": "test", "output_dir": str(path.parent / "out"), "samples": samples}
    data.update(extra)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def sample_entry(sample_id: str, xenium_truth, protein_truth, **protein) -> dict:
    """One sample entry for a test configuration."""
    return {
        "id": sample_id,
        "transcriptomics": {"type": "xenium", "path": str(xenium_truth.path)},
        "protein": {"image": str(protein_truth.path), **protein},
    }


@pytest.fixture(scope="session")
def large_section(tmp_path_factory: pytest.TempPathFactory) -> synthetic.XeniumTruth:
    """A larger section (24 × 24 cells, about 300 µm) for tile-based checks."""
    layout = synthetic.make_layout(n_rows=24, n_cols=24, seed=3)
    return synthetic.write_xenium(layout, tmp_path_factory.mktemp("xenium") / "large", seed=3)
