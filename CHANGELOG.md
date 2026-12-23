# Changelog

All notable changes to anzu are listed here. Dates use the format DD/MM/YYYY.

## 0.1.0 (23/12/2026)

First public release. anzu packages a workflow for 10x Genomics Xenium data and protein imaging (for example CODEX/PhenoCycler) of the same tissue section, cell by cell. It also works with one of the two. Developed and tested on Xenium with CODEX.

### Inputs

- Xenium output folders from Xenium Onboard Analysis or Xenium Ranger: cells, cell and nucleus outlines, gene counts, transcripts, the DAPI morphology image.
- Protein images as multichannel (pyramidal) TIFF or OME-TIFF, read lazily in tiles. Channel names from the file or a CSV file, with cleaning and renaming. Placement on the Xenium image grid, or the original image with a 3 × 3 affine matrix (µm or Xenium Explorer format).
- Xenium Protein images (Xenium Onboard Analysis 4.0 and later): zero pixels left out and 10x's offset of 100 subtracted in the protein channels (`protein.xenium_protein`).
- Samples with Xenium data only, and samples with a protein image only, with cell outlines from a GeoJSON file (as QuPath exports it, or plain in pixels or µm) or a label image. anzu checks that such outlines fit the nuclear stain. One run may mix samples with and without a modality: each step uses the samples that have the data it needs, and lists what it left out.
- Stained structures, such as amyloid plaques or vessels: from a channel of the protein image or of another registered image, or as ready-made outlines.
- One YAML configuration for all sections, validated with readable messages; `anzu init` writes a template with every setting, its default and an explanation.

### Steps

- `anzu inspect`: pixel sizes, data types, channel names, placement, and the fit of provided cell outlines.
- `anzu qc-registration`: the protein DAPI against the Xenium DAPI in tiles over the whole section, with sub-pixel offsets, a shift map and an affine fit that separates offset, rotation and scale.
- `anzu quantify`: mean, standard deviation, saturated-pixel fraction and optionally the median of every channel in every cell, nucleus and cytoplasm, at the protein image's own resolution and independent of the tile size.
- `anzu qc`: cell IDs and coordinates; per channel saturation, low signal (separate thresholds for 8-bit and 16-bit images), background, signal over background, suspected tiling and tissue without protein data; a warning when little or sparse tissue is found; cell filters on RNA counts and protein intensity, with maps of the removed cells.
- `anzu structures`: finds the tissue, the region where the stain was acquired and the structures in it, with a threshold per sample, and measures each cell's distance to the nearest structure. Cells for which unstained tissue or a cut structure is closer are marked as censored. Objects are flagged by size, shape and position, and can be kept, left out or corrected by hand, in a table or in an image viewer such as QuPath.
- `anzu agreement`: RNA and protein for marker pairs, with rank-based statistics against chance, per section and compartment.
- `anzu integrate`: normalization of each modality, clustering of each modality, and joint clustering by anchored refinement (default; with a spatial check that flags subclusters following the acquisition tiles), weighted nearest neighbors, concatenated PCA or MOFA+ (optional). A stability check repeats every clustering with other random seeds and warns when the clusters depend on the seed. Optional Harmony correction between sections, for RNA and protein separately.
- `anzu proximity`: by distance to the nearest structure, the relative density and share of the cells of each cluster and of the transcripts of each gene, per sample, per donor and for all donors.
- `anzu run`: every step in order, each in its own process, skipping steps whose inputs and settings have not changed. Earlier results are kept when an input is missing, and a step that was stopped halfway runs again.
- `anzu overlay`: images, outlines and transcripts of one region, for a closer look.
- `anzu example`: two small synthetic sections and a configuration, to try anzu without data, also as a protein-only example.

### Outputs

- One self-contained HTML report with every check, figure and finding, and a run summary.
- `anzu.h5mu` (MuData) with the modalities, every clustering, embedding and graph, and the distances to structures, and Parquet and CSV tables.
- Optional exports: a Seurat object for Seurat 5 and 6 (`anzu export --to seurat`, through a bundled R script) and a SpatialData store (`--to spatialdata`).

### Documentation and development

- README, a tutorial for Xenium with CODEX, a page on CODEX on its own, pages on structures and proximity, methods and design choices with references, outputs and exports, a configuration reference and the Python API, published as a documentation site.
- Tests with pytest and testthat on synthetic data, run in continuous integration on macOS and Linux; a data guard that keeps data files and private strings out of the repository.
