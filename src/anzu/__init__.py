"""anzu: cell-level combination of spatial transcriptomics and protein imaging.

anzu packages a workflow: it reads an imaging-based spatial transcriptomics dataset (for
example a 10x Xenium output folder) and a protein image of the same tissue section (for
example CODEX), checks how well they line up, measures protein per cell, and analyzes the
two modalities separately and together. It builds on SpatialData, scanpy and muon.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # The distribution is called "anzu-spatial" on PyPI; the import name is "anzu".
    __version__ = version("anzu-spatial")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "unknown"

__all__ = ["__version__"]
