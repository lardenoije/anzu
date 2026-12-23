<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/anzu-lockup-dark.svg">
    <img alt="anzu" src="docs/logo/anzu-lockup-light.svg" height="64">
  </picture>
</h1>

[![DOI: 10.5281/zenodo.25576779](https://zenodo.org/badge/DOI/10.5281/zenodo.25576779.svg)](https://doi.org/10.5281/zenodo.25576779)

anzu combines [10x Genomics Xenium](https://www.10xgenomics.com/platforms/xenium) imaging-based spatial transcriptomics with multiplexed protein imaging (for example [CODEX/PhenoCycler](https://www.akoyabio.com/phenocycler/)) of the **same tissue section**, cell by cell. From a Xenium output folder and a protein image registered to it, it measures every protein channel in every Xenium cell, checks the quality of each step, compares the two modalities, and clusters them separately and together. It can also measure how cells and transcripts are spread around stained structures in the section, such as amyloid plaques or vessels. It writes a report and files for further analysis in R ([Seurat](https://satijalab.org/seurat/)) or Python ([SpatialData](https://spatialdata.scverse.org), [scanpy](https://scanpy.readthedocs.io)).

anzu also works with one of the two modalities: Xenium data without a protein image, or a protein image without Xenium data, with cell outlines you provide (see [Which data you need](#which-data-you-need)).

anzu packages a practical workflow, built mostly on existing tools (listed under [Credits](#credits)), so that a combined RNA and protein analysis of same-section data can be run, checked and repeated. Where a step is anzu's own heuristic rather than a published method, [docs/methods.md](docs/methods.md) says so.

## What anzu does

All sections of a study are configured in one YAML file. `anzu run` goes through these steps in order:

1. **Checks the inputs:** pixel sizes, data types, channel names, and whether the protein image lines up with the Xenium image as configured. For cell outlines you provide, it also checks that they fit the image.
2. **Checks the registration:** compares the protein image's DAPI channel with the Xenium DAPI in tiles over the whole section, with sub-pixel offsets, a shift map and an affine fit that separates offset, rotation and scale.
3. **Quantifies the protein channels:** mean, standard deviation and saturated-pixel fraction (and optionally the median, at the cost of speed) of every channel in every cell, nucleus and cytoplasm, inside the cell outlines. Whole-slide images are read in tiles, never loaded whole.
4. **Checks the channels and cells:** flags channels that are saturated, low-signal or suspected of tiling (brightness steps at the seams of stitched acquisition tiles), estimates each channel's background, maps tissue without protein data, warns when it finds too little of the tissue, and filters cells by RNA counts and protein intensity, showing where removed cells are.
5. **Finds stained structures** (optional), such as amyloid plaques or vessels, in a channel of the protein image or of another registered image, or reads outlines you provide. It measures each cell's distance to the nearest structure, and marks cells near unstained tissue or a cut structure, where that distance is uncertain. Single objects can be kept, left out or corrected by hand ([docs/structures.md](docs/structures.md)).
6. **Compares RNA and protein** for genes and proteins in both panels: whether cells with transcripts of a gene have more of its protein, against chance.
7. **Clusters** RNA and protein separately and together. By default, one modality defines the clusters and the other may split a cluster only when the split is stable and appears in several sections; [weighted nearest neighbors](https://satijalab.org/seurat/articles/weighted_nearest_neighbor_analysis) (WNN), concatenated principal components and [MOFA+](https://biofam.github.io/MOFA2/) are options. Subclusters that follow the acquisition tiles are flagged as potential artifacts, and anzu warns when the clusters of a modality depend on the random seed, because its cells then do not form clear groups.
8. **Describes what surrounds the structures** (when there are any): how common the cells of each cluster and the transcripts of each gene are by distance to the nearest structure, per donor and for all donors together. Distance is continuous, without bands to choose, and transcripts are counted by their position, whichever cell they were assigned to ([docs/proximity.md](docs/proximity.md)).
9. **Reports and exports:** one HTML report with every check, figure and finding, all numbers as tables, a [MuData](https://mudata.readthedocs.io) file with the modalities and all clusterings, and optionally a Seurat object (for Seurat 5 and 6) and a SpatialData store. Distances to structures are included in all of them.

On a rerun, `anzu run` skips steps whose inputs and settings have not changed. Every step can also be run by itself (`anzu --help` lists them), and `anzu overlay` draws the images, outlines and transcripts of one region for a closer look.

## Which data you need

| Data | What anzu does with it | Start with |
|---|---|---|
| Xenium and a registered protein image of the same section | All steps | [docs/tutorial.md](docs/tutorial.md) |
| Xenium only | All steps except the registration check, the protein steps, the RNA and protein comparison and the joint clustering | [docs/tutorial.md](docs/tutorial.md), without the `protein` settings |
| A protein image only, for example CODEX, with cell outlines from [QuPath](https://qupath.github.io) (GeoJSON) or a segmentation mask | All steps except the registration check, the RNA steps, the RNA and protein comparison and the joint clustering | [docs/protein_only.md](docs/protein_only.md) |

Structures can be added to each of these, from a stain or as ready-made outlines. One run may mix samples with and without a modality: each step uses the samples that have the data it needs, and the report lists what was left out and why.

## What anzu does not do

- **Cell segmentation.** anzu uses the outlines in a file you provide for samples without Xenium data, and otherwise the cell and nucleus outlines in the Xenium folder (from [Xenium Onboard Analysis](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest), or re-imported with [Xenium Ranger](https://www.10xgenomics.com/support/software/xenium-ranger/latest)).
- **Registration.** The protein image is registered to the Xenium DAPI beforehand, for example with [image2image](https://github.com/vandeplaslab/image2image), [VALIS](https://valis.readthedocs.io/) or [Xenium Explorer](https://www.10xgenomics.com/support/software/xenium-explorer/latest). anzu measures how good the registration is, but does not correct it.
- **Image correction.** Tiling artifacts, uneven background and saturation are detected and reported, not corrected.
- **Cell type annotation.** External labels (for example from [RCTD](https://github.com/dmcable/spacexr)) can be added and are used in the report.
- **Other spatial analyses.** Beyond maps and distances to structures, spatial analyses such as cell neighborhoods, spatial domains and spatially aware integration are left to other tools.
- **Tests of distance effects.** The curves by distance to structures are descriptions. Statistical models of each gene and protein against distance are planned for a later version.

## Installation

anzu needs Python 3.12 or later and runs on macOS and Linux.

```bash
pip install anzu-spatial
```

The package is called `anzu-spatial`; the command and the Python module are `anzu`. A separate environment is recommended, for example with conda or mamba:

```bash
mamba create -n anzu python=3.13 pip
mamba activate anzu
pip install anzu-spatial
```

Optional extras: `pip install "anzu-spatial[mofa]"` for MOFA+ and `pip install "anzu-spatial[harmony]"` for [Harmony](https://github.com/immunogenomics/harmony) correction of differences between sections (RNA, protein or both). For the Seurat export, R needs Seurat, anndataR and rhdf5 (installation commands in [docs/exports.md](docs/exports.md)).

## Quick start on synthetic data

anzu can write a small synthetic example: two sections of 576 cells each, with a protein image registered to each (the second slightly shifted, so the registration check has something to find).

```bash
anzu example anzu_example
anzu run anzu_example/anzu.yaml
```

Then open `anzu_example/anzu_output/report.html`. The configuration in `anzu_example/anzu.yaml` is a short version of what a real study needs. `anzu example --protein-only` writes an example without Xenium data instead. Neither example contains structures. `anzu init study.yaml` writes a template with every setting, its default and an explanation.

## Your own data

[docs/tutorial.md](docs/tutorial.md) walks through an analysis of Xenium and CODEX data of the same section: segmentation and registration before anzu, the configuration, optional structures, running, reading each report section, and the settings to change afterwards. For a CODEX image without Xenium data, start with [docs/protein_only.md](docs/protein_only.md).

## Documentation

| Page | Contents |
|---|---|
| [docs/tutorial.md](docs/tutorial.md) | Xenium and CODEX from start to finish |
| [docs/protein_only.md](docs/protein_only.md) | CODEX on its own: cells from QuPath or a mask, configuration, checks |
| [docs/structures.md](docs/structures.md) | Stained structures: how they are found, uncertain distances, and correcting the result by hand |
| [docs/proximity.md](docs/proximity.md) | Cells and transcripts by distance to structures: the measures, donors, settings and outputs |
| [docs/methods.md](docs/methods.md) | What each step does and why, what it was designed for, where it falls short, and references |
| [docs/exports.md](docs/exports.md) | Every output file, and how to continue in R (Seurat) and Python (SpatialData) |
| [docs/development.md](docs/development.md) | Setting up a development copy, checks and tests |
| [CHANGELOG.md](CHANGELOG.md) | Changes per version |

## Limitations

- **Upstream steps decide the quality.** Results depend on segmentation and registration done before anzu. anzu measures registration quality but cannot fix it.
- **Whole-cell means mix compartments** and pick up signal from neighboring cells in dense tissue; membrane markers are most affected. Nucleus and cytoplasm are measured too, and can be chosen per channel.
- **8-bit protein images** limit dynamic range: bright channels saturate and dim channels have few intensity levels. anzu reports this but cannot recover the lost information.
- **Tile seams are detected, not corrected.** Clusters can still follow seams; check the spatial maps and the tiling flag on subclusters. The flag on a channel ("suspected tiling") is a suspicion to confirm on the channel map; anzu does not remove the channel.
- **RNA and protein agreement is weak per cell** for sparse targeted gene panels; anzu reads agreement from rank-based comparisons against chance, not from per-cell correlation.
- **Per-section scaling of protein values** assumes similar cell composition across sections.
- **Structures depend on the stain.** The default settings suit any stain and leave out only likely technical artifacts, so folds, debris or other stained objects can be counted as structures. Check the galleries in the report and adjust the settings per stain.
- **Distance can stand in for tissue region.** Far from a structure may also mean another layer or region, so differences by distance are not necessarily an effect of the structure.
- **Thresholds are starting points.** The flags for channels, registration and refinement use defaults set on limited data; the report shows the underlying numbers so they can be judged. The low-signal threshold for 16-bit images was set on one small public dataset.
- **Tested platforms.** anzu was developed and tested on Xenium with CODEX. Xenium Protein images are handled as well. Other protein imaging platforms registered to Xenium should work, but may need adjustments; the transcriptomics side currently reads Xenium only.

[docs/methods.md](docs/methods.md) discusses each of these in more detail.

## Credits

The concept of anzu comes from an earlier workflow for integrating Xenium with registered CODEX imaging, developed by Roy Lardenoije at the Gonçalves Lab, Delft University of Technology: [xenium-codex-workflow](https://github.com/joanagoncalveslab/xenium-codex-workflow). That workflow, a set of scripts and procedures in R, Python and QuPath, introduced the approach anzu follows: measuring the registered protein image in the Xenium cell outlines, so that each cell has both its transcripts and its protein intensities. anzu is a separate implementation and contains no code from it.

The distance analysis (distances from cells to stained structures such as amyloid plaques, and cell type composition by distance) follows the approach of [Kruse, Lardenoije et al. (2025)](https://doi.org/10.1101/2025.09.12.675904), section "Integration of spatial transcriptomics and histopathology".

anzu builds on these packages; please cite the ones your analysis relies on (references are in [docs/methods.md](docs/methods.md)).

| Package | Used for | License |
|---|---|---|
| [SpatialData](https://spatialdata.scverse.org) and [spatialdata-io](https://github.com/scverse/spatialdata-io) | Reading Xenium output, the SpatialData export | BSD-3-Clause |
| [scanpy](https://scanpy.readthedocs.io) and [anndata](https://anndata.readthedocs.io) | RNA processing, neighbor graphs, Leiden clustering, UMAP | BSD-3-Clause |
| [muon](https://muon.readthedocs.io) and [mudata](https://mudata.readthedocs.io) | Multimodal container, weighted nearest neighbors | BSD-3-Clause |
| [python-igraph](https://python.igraph.org) | Leiden clustering (through scanpy) | GPL-2.0-or-later; imported, not copied or modified |
| [tifffile](https://github.com/cgohlke/tifffile), [scikit-image](https://scikit-image.org), [shapely](https://shapely.readthedocs.io), [dask](https://www.dask.org), [zarr](https://zarr.dev) | Reading images in tiles, image processing, cell outlines | BSD-3-Clause; zarr MIT |
| [numpy](https://numpy.org), [pandas](https://pandas.pydata.org), [pyarrow](https://arrow.apache.org), [matplotlib](https://matplotlib.org) | Computation, tables, figures | BSD-3-Clause; pyarrow Apache-2.0; matplotlib PSF-based |
| [pydantic](https://docs.pydantic.dev), [PyYAML](https://pyyaml.org), [Typer](https://typer.tiangolo.com), [Jinja2](https://jinja.palletsprojects.com) | Configuration, command line, report | MIT; Jinja2 BSD-3-Clause |
| [mofapy2](https://github.com/bioFAM/mofapy2) (optional) | MOFA+ joint factors | LGPL-3.0 |
| [harmonypy](https://github.com/slowkow/harmonypy) (optional) | Harmony correction between sections | GPL-3.0-or-later |
| [Seurat](https://satijalab.org/seurat/), [anndataR](https://bioconductor.org/packages/anndataR/), [rhdf5](https://bioconductor.org/packages/rhdf5/) (R) | The Seurat export | MIT; rhdf5 Artistic-2.0 |

## Citation

If you use anzu, cite it as described in [CITATION.cff](CITATION.cff) (GitHub shows it under "Cite this repository"), with the DOI [10.5281/zenodo.25576779](https://doi.org/10.5281/zenodo.25576779), and cite the tools it builds on. The citation file also lists the [original workflow and the preprint](#credits) anzu is based on.

This DOI stands for all versions and leads to the newest one. To cite the exact version you used, take its own DOI from the list of versions on that page.

## License

BSD-3-Clause. See [LICENSE](LICENSE). One core dependency, python-igraph, is licensed under GPL-2.0-or-later; anzu imports it without copying or modifying it.
