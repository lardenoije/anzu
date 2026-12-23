# Tutorial: Xenium and CODEX on the same section

This tutorial takes you from a 10x Genomics Xenium run and a CODEX/PhenoCycler image of the same tissue section to a combined RNA and protein analysis with anzu, optionally with the distances of cells and transcripts to stained structures such as plaques or vessels. Paths in the examples are placeholders, change them to match your own data.

The steps are:

1. [What you need](#1-what-you-need)
2. [Before anzu: segmentation](#2-before-anzu-segmentation)
3. [Before anzu: registration](#3-before-anzu-registration)
4. [Install anzu](#4-install-anzu)
5. [Write the configuration](#5-write-the-configuration)
6. [Check the inputs](#6-check-the-inputs)
7. [Run anzu](#7-run-anzu)
8. [Read the report](#8-read-the-report)
9. [Change settings and rerun](#9-change-settings-and-rerun)
10. [Continue in R or Python](#10-continue-in-r-or-python)

Further explanation of each step and the limitations are in [methods.md](methods.md).

## 1. What you need

Per tissue section:

- **A Xenium output folder**, as written by [Xenium Onboard Analysis](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest) (XOA) or by [Xenium Ranger](https://www.10xgenomics.com/support/software/xenium-ranger/latest) after re-segmentation: the folder that contains `experiment.xenium`. anzu reads the cells, their outlines and the gene counts from it, and uses its DAPI image as the reference for everything else.
- **A CODEX image of the same section**, stained and imaged after the Xenium run, with a DAPI channel. anzu reads multichannel OME-TIFF files, as registration tools export them; their metadata carries the channel names and pixel size that anzu needs. For other TIFF files, give the channel names in a CSV file and the pixel size in the configuration (section 3.1).
- **A registration of the CODEX image to the Xenium DAPI image**, made with a registration tool before anzu runs (section 3).
- **Optionally, cell type labels** per Xenium cell, for example from [RCTD](https://github.com/dmcable/spacexr) with a single-cell reference: a CSV file with the columns `cell_id` and `label`.
- **Optionally, stained structures**, such as amyloid plaques or vessels: a channel of the CODEX image, another registered image of the same section (registered like the CODEX image, section 3), or outlines you already have (GeoJSON or a mask).

The CODEX image is optional as well (section 5). For a CODEX image without Xenium data, see [CODEX on its own](protein_only.md): you then need the outlines of its cells, for example from QuPath.

You also need Python 3.12 or later. R is only needed for the Seurat export.

All sections of one study go into one configuration and one run, so that clusters are comparable across sections.

## 2. Before anzu: segmentation

anzu does not segment cells. It uses the cell and nucleus outlines in the Xenium folder, and measures the protein channels inside exactly those outlines, so both modalities describe the same cells.

You can keep the segmentation that XOA made, or segment again (for example with [Cellpose](https://github.com/MouseLand/cellpose) on the Xenium DAPI) and rebuild the Xenium output folder with Xenium Ranger (`xeniumranger import-segmentation`). anzu reads the outlines from the cell and nucleus boundary files, so nucleus and cytoplasm can be measured separately when the folder has nucleus outlines.

## 3. Before anzu: registration

The CODEX image is taken on a different microscope after the Xenium run, so it is shifted, rotated and possibly slightly scaled against the Xenium image. Registration finds the transformation that lines up the CODEX DAPI with the Xenium DAPI. anzu does not register images, but it measures how well a registration worked (section 8).

### 3.1 What anzu needs

anzu accepts the CODEX image in one of two forms, set per section with `protein.placement`:

- **On the Xenium grid (`placement: reference_grid`, the default).** The registration tool has resampled the CODEX image onto the Xenium DAPI image: same width and height in pixels, same pixel size. anzu checks this and refuses an image that does not match.
- **The original image plus a matrix (`placement: affine`).** The CODEX image as the instrument wrote it, plus a CSV file with a 3 × 3 affine matrix (three rows of three numbers, no header). The matrix maps CODEX pixel coordinates (x, y) either to Xenium micrometers (`transform_format: um`) or to Xenium image pixels (`transform_format: xenium_explorer`, the format Xenium Explorer writes). The last row must be `0, 0, 1`.

The second form is smaller and avoids interpolation: CODEX pixels are about 0.5 µm across and Xenium pixels about 0.2 µm, so a resampled copy has about five to six times as many pixels as the original without holding more information. The first form is what most registration tools export, and it is the only form when the registration is not affine (for example non-linear).

Whichever tool you use, check before exporting:

1. **Register to the DAPI image anzu uses.** That is, in the Xenium folder, the first that exists of: `morphology_focus/ch0000_dapi.ome.tif` (XOA 4 and later), `morphology_focus/morphology_focus_0000.ome.tif` (XOA 2 and 3), `morphology_focus.ome.tif` (XOA 1). The resampled image must match its size and pixel size.
2. **Keep the DAPI channel** in the exported CODEX image. anzu compares it with the Xenium DAPI to measure the registration, tile by tile and cell by cell.
3. **Keep the original bit depth.** Registration tools often convert the image they register on to 8-bit; that is fine, as long as the exported image keeps the original data type. If the CODEX software can export 16-bit images, prefer them: in an 8-bit image, bright channels saturate at 255 and dim channels have only a few intensity levels (anzu warns about both).
4. **Keep the channel names and pixel size.** anzu reads both from the OME-TIFF metadata. If the export loses the names, list them in a CSV file with the columns `index` and `name` and point `protein.channel_names` to it; if it loses the pixel size, set `protein.pixel_size_um`.
5. **Write a tiled, pyramidal OME-TIFF** if the tool offers it. anzu reads the image in tiles and uses the lower-resolution levels for overviews; without them, it still works but is slower. `anzu inspect` tells you when a file is not tiled or has no pyramid.
6. **Note any cropping.** Areas cut away during registration become zeros in the exported image. anzu reports them as tissue without protein data and leaves the cells there unmeasured.

### 3.2 With image2image

[image2image](https://github.com/vandeplaslab/image2image) is a graphical application for whole-slide image registration with elastix. Its Elastix app works on a project folder (`<name>.wsireg`), as wsireg does. It needs Python 3.11 or later and a Qt backend; install it in its own Python environment (checked 30/11/2026):

```bash
python -m pip install "image2image[pyqt6]"
i2elastix          # opens the Elastix app
```

In the Elastix app:

1. **Load the images.** Add the Xenium DAPI image (above) and the CODEX image. Check the pixel size of each, and correct it in the image's settings if the metadata was read wrongly.
2. **Pre-process for registration.** These settings only change the copy that is registered, not the exported image.
   - For the CODEX image, register on the DAPI channel only. The Xenium image has only DAPI, and DAPI is what the two images share.
   - Histogram equalization or contrast enhancement often helps the two DAPI images look alike.
   - If the CODEX image is flipped or rotated against the Xenium image, set a flip, rotation or translation, so the registration starts close to the answer.
   - Down-sampling speeds up registration. Check the result at full resolution afterwards (anzu does).
3. **Mask or crop** areas that should not drive the registration, such as folds, debris or tissue present in only one image.
4. **Set the registration path:** the CODEX image is the source, the Xenium DAPI image the target. A rigid stage followed by an affine stage suits most same-section pairs. The affine stage matters even when it looks close to the identity: a scale error of 0.1% is 10 µm across a 10 mm section. Non-linear stages are available for local distortions; use them only when anzu's registration check shows local errors that an affine transformation cannot remove.
5. **Choose the export:** export the CODEX image transformed onto the target, with all channels. Check which bit depth the export writes (point 3 of section 3.1).
6. **Run the registration**, in the app or on the command line.

The registered images are written to the project's `Images` folder and the transformations to `Transformations`. image2image writes its transformations in elastix's own format, which anzu does not read, so use the registered image on the Xenium grid (`placement: reference_grid`).

### 3.3 Other tools

- **[VALIS](https://valis.readthedocs.io/)** (Python package `valis-wsi`) registers whole-slide images rigidly and non-rigidly from Python. It needs a JDK (Java) and libvips, and its documentation lists Python 3.9 or 3.10 (checked 30/11/2026), so install it in its own environment. Make the Xenium DAPI image the reference (`reference_img_f`), register, and save the CODEX image warped onto the reference (`warp_and_save_slide`, cropped to the reference). `non_rigid=False` keeps only the rigid part. VALIS's documentation explains how to choose the channel it registers on. Check the saved image with `anzu inspect`, which confirms whether it is on the Xenium grid.
- **[Xenium Explorer](https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment)**, 10x Genomics' viewer, has an image alignment tool for images taken after a Xenium run: you place matching points in both images, and it writes an alignment matrix as a CSV file. Use it with the original CODEX image and `placement: affine`, `transform_format: xenium_explorer`. Check 10x's documentation for the image formats and sizes it accepts.

## 4. Install anzu

anzu needs Python 3.12 or later. With conda or mamba (for example from miniforge):

```bash
mamba create -n anzu python=3.13 pip
mamba activate anzu
pip install anzu-spatial
anzu --version
```

Until the first release is on PyPI, install from a copy of the repository instead: `pip install /path/to/anzu`.

For the Seurat export, R needs Seurat (5 or 6), anndataR and rhdf5 ([exports.md](exports.md) lists the installation commands).

To see every step and the report before using your own data, `anzu example anzu_example` writes two small synthetic sections and a configuration, and `anzu run anzu_example/anzu.yaml` runs them in about a minute. The example has no structures, so the report has no structures and proximity results.

## 5. Write the configuration

anzu reads all settings from one configuration file in YAML. Write a template with every setting, its default and an explanation:

```bash
anzu init study.yaml
```

Only the project name, the output folder and the sections are required; every other setting can stay at its default. A configuration for two sections, one registered with image2image (on the Xenium grid) and one aligned in Xenium Explorer (original image plus matrix), to show both forms:

```yaml
project: Xenium and CODEX, two sections
output_dir: /path/to/anzu_output          # every output goes here

samples:
  - id: S1                                  # short name: letters, digits, dots, dashes, underscores
    transcriptomics:
      type: xenium
      path: /path/to/xenium/S1/outs         # the folder with experiment.xenium
    protein:
      image: /path/to/S1.wsireg/Images/S1_codex_registered.ome.tiff
      placement: reference_grid             # resampled onto the Xenium DAPI image
      nuclear_channel: DAPI                 # name of the CODEX DAPI channel
    labels: /path/to/labels/S1_rctd.csv     # optional: cell_id, label
  - id: S2
    transcriptomics:
      type: xenium
      path: /path/to/xenium/S2/outs
    protein:
      image: /path/to/S2_codex_original.ome.tiff
      placement: affine                     # original image plus a matrix
      transform: /path/to/S2_alignment.csv
      transform_format: xenium_explorer     # or um

channels:
  rename: {"Pan-Cytokeratin": PanCK}        # optional: shorter names
  exclude: [Blank1, Blank2]                 # channels left out of every analysis

marker_pairs:                               # genes and proteins measured in both modalities
  - {gene: PTPRC, protein: CD45}
  - {gene: CD68, protein: CD68}
  - {gene: CD3E, protein: CD3}

export:
  formats: [seurat, spatialdata]
```

Points to decide:

- **Sample IDs.** Every cell is identified by its sample ID plus its Xenium `cell_id` (for example `S1:aaabbbcc-1`), because Xenium cell IDs repeat between sections. Choose short IDs; they appear in every table and figure.
- **Sections without a protein image.** Leave out the `protein` block. The section is then analyzed with RNA only: it is clustered with the other sections, and left out of the protein steps, the RNA and protein comparison and the joint clustering (the report lists it under each). A run where no section has a protein image skips the protein steps altogether.
- **Sections without Xenium data.** Leave out the `transcriptomics` block and give the cell outlines instead ([CODEX on its own](protein_only.md)).
- **Channel names.** anzu cleans the names in the image (by default it strips a fluorophore suffix such as ` - Opal 520 (Cy3)`; see `channels.clean_patterns`), then applies `channels.rename`. The names after cleaning are the ones you use everywhere else in the configuration. `anzu inspect` prints them.
- **Channels to exclude.** Start with only the obvious ones (empty cycles, blanks). The report's channel checks help decide on the rest (section 8).
- **Marker pairs.** Pairs of a gene in the Xenium panel and the protein it encodes. They are the only direct check that both modalities agree, cell by cell, so list every pair the two panels share.
- **Analysis compartment.** Every channel is measured in the whole cell, the nucleus and the cytoplasm. Clustering uses the whole cell unless set otherwise, per channel (`channels.analysis_compartment`, for example `{default: cell, Ki67: nucleus}`).

### Structures (optional)

To measure how far each cell is from stained structures, list them per section under `structures`. Each entry has a name, shared between the sections, and one source:

```yaml
samples:
  - id: S1
    donor: D1                               # optional: sections of one donor are added up
    transcriptomics:
      type: xenium
      path: /path/to/xenium/S1/outs
    protein:
      image: /path/to/S1.wsireg/Images/S1_codex_registered.ome.tiff
    structures:
      - name: vessels                       # a channel of the CODEX image
        channel: CD31
      - name: plaques                       # a channel of another registered image
        image: /path/to/S1_abeta_registered.ome.tiff
        channel: Abeta
        nuclear_channel: DAPI               # optional: checks this image's registration too
      - name: regions                       # ready-made outlines, here exported from QuPath
        polygons: /path/to/S1_regions.geojson
        polygon_units: reference_px         # pixels of the Xenium image; um for micrometers

structures:
  settings:
    plaques:                                # settings per structure name, all optional
      threshold: triangle                   # the default; or otsu, mad, or a fixed number
```

anzu segments the stained structures itself, unless you give outlines. Start with the default settings and adjust them after looking at the report (section 9): the defaults suit any stain and only leave out likely technical artifacts (very small objects, and objects at the tissue edge). [Structures and curation](structures.md) explains the settings, and how to correct single objects.

One setting to check beforehand is `background_um` (100 µm): anzu subtracts the background at this scale, which hollows out solid structures wider than about half of it. Set it to more than twice the width of your widest solid structure, or to 0 for no subtraction.

## 6. Check the inputs

```bash
anzu inspect study.yaml
```

This reads only metadata and takes seconds. It reports, per section: the XOA version and pixel size, the CODEX image's channels, data type, pixel size, tiling and pyramid, and whether the image lines up with the Xenium image as configured. Fix every failure before going on. Typical ones:

- the image is not on the Xenium grid (size or pixel size differ): check the registration target and export, or use `placement: affine`;
- the nuclear channel is not found: set `protein.nuclear_channel` to the DAPI name that `inspect` lists;
- channel names are missing or not unique: provide `protein.channel_names`, or adjust `channels.clean_patterns` and `channels.rename`.

## 7. Run anzu

```bash
anzu run study.yaml
```

This runs every step in order, each in its own process: inspect, registration check, protein quantification, quality control (QC), structures (their outlines and each cell's distance to them), RNA and protein agreement, clustering, proximity (cell types and transcripts by distance to the structures), the exports in `export.formats`, and the report. Steps that no section needs are left out, and the report says why: the protein steps without a CODEX image, structures and proximity without structures. The run stops at the first failed check, and the report shows why.

Whole-slide images are read in tiles and never loaded whole, so memory use stays modest, but a run of several whole sections takes a while, mostly in quantification, structures and clustering. `anzu run` records a fingerprint of each step (the anzu version, the settings the step reads, and the name, size and modification time of its input files). When you run it again, steps whose fingerprint has not changed are skipped, so a rerun after a settings change only repeats the steps that change affects. `anzu run study.yaml --from integrate` reruns from a given step; `--force` reruns everything.

The steps can also be run one at a time (`anzu qc-registration study.yaml`, `anzu quantify study.yaml`, and so on); `anzu --help` lists them.

## 8. Read the report

Open `report.html` in the output folder. It opens with the run summary: which steps ran or were skipped and why, the time and peak memory of each step, and every warning and failure with a link to its section. The run summary also holds the configuration and the software versions used, so the report documents the run.

Maps of the tissue and image crops carry a scale bar, a round length in µm that fits the panel (turn it off with `figures.scale_bar: false`). Every figure is also saved as SVG in `figures/`, for editing.

Each section below says what is checked and what to do about a warning. Thresholds are settings (in parentheses); the defaults are a starting point, not validated limits.

### Inputs

What `anzu inspect` found (section 6). An 8-bit warning here explains later warnings about saturation and low signal.

### Registration

The CODEX DAPI is compared with the Xenium DAPI in tiles spread over the tissue (`qc.registration.tile_um`, 100 µm). For each tile, the remaining offset is measured with sub-pixel precision, and an affine fit over all tiles separates a constant offset from leftover rotation and scale.

- **Median offset** above 1 µm warns, above 3 µm fails (`warn_median_um`, `fail_median_um`). Cells are about 10 µm across, so a few micrometers move part of each cell's signal to its neighbor.
- **The shift map** shows the offset per tile as arrows. Arrows that all point one way mean a constant shift; arrows turning around the section mean leftover rotation; arrows pointing outward or inward mean a scale difference. Arrows that change only in one region point to a local distortion (a fold or a tear).
- **Reliable tiles** are tiles where the two DAPI images correlate after correcting the shift. Fewer than 30% reliable tiles (`min_reliable_fraction`) means the images differ too much to measure: check the example tiles for faint or damaged DAPI.

If the registration warns or fails, register again (for example add an affine stage, mask the damaged area, or start from a better initial rotation) and rerun. anzu does not correct a registration.

### Cell IDs and coordinates

anzu recomputes each cell's centroid from its outline and compares it with Xenium's own centroid. They should agree to well under a micrometer (warn at 0.5 µm, fail at 2 µm); a larger difference points to a mix-up of coordinates or IDs, not to biology. The coverage map shows cells partly or fully outside the CODEX image, for example in cropped areas (warn above 1% of cells).

### Protein quantification

- **Channel distributions:** per-cell mean intensity per channel and section. Sections with similar tissue should have similar shapes; a section shifted as a whole points to a staining or imaging difference.
- **Nucleus-to-cytoplasm ratio:** DAPI and other nuclear markers should sit to the right of zero, membrane and cytoplasmic markers at or to the left. A nuclear marker at zero points to a registration error at the scale of single cells.
- **Per-cell DAPI correlation:** within each cell, the CODEX DAPI is correlated with the Xenium DAPI. A median below 0.5 warns (`quantify.dapi_correlation_warn`). This is the registration check at the scale of cells.

### Channels

For every channel and section: saturation, zero pixels, intensity levels used, cell signal, background, and tile seams. A channel is flagged:

- **saturated** when more than 1% of the pixels inside cells are at the data type's maximum (255 in an 8-bit image). A saturated pixel records that maximum whatever the true intensity was, so the mean of a bright cell is lower than its true value, and bright cells look more alike than they are: a cell twice as bright as another can get almost the same mean. Dim cells are not affected. Exporting the image at 16 bits, or imaging with a shorter exposure, avoids this;
- **low-signal** when the brightest cells stand out from a typical cell by less than about one intensity level in an 8-bit image (a separate, lower threshold applies to 16-bit images; [methods.md](methods.md), section 3);
- **suspected tiling** when straight brightness steps, as at the stitching seams of the acquisition tiles, are large compared with the cell signal. Such channels can make clusters follow the tile grid. Confirm it on the channel map: tiling shows as straight stripes or blocks.

The channel maps show each channel at low resolution, scaled so that dim structure and seams become visible. Flags are advice: no channel is removed unless you list it in `channels.exclude`. A dim marker can be flagged low-signal and still agree well with its gene (see the agreement section), so decide with both in view.

The orange line on the first channel map is the edge of the tissue that these checks use. If it leaves out parts of the tissue, background values and flags are unreliable. anzu warns when "little or sparse tissue" was found, compared with where the cells lie, and names the setting to change: a larger `structures.tissue.close_um` gives a more tolerant mask.

### Cell filters

The filters are RNA filters (at least 10 counts and 3 genes, `rna.filters`) and protein filters (the cell must have protein pixels; the brightest 1% by total intensity are removed, `protein.filters`). Each filter figure also maps where the removed cells are. Removed cells that cluster in one region point to an artifact there (a fold, bubble or bright debris) rather than to single unusual cells.

Removed cells are left out of the analysis, but not deleted from the tables:

- `tables/cells_qc.parquet` keeps every cell, with one true/false column per filter and a `keep` column that is true for cells that pass all of them. The protein tables (`tables/protein_<stat>.parquet`) also keep every cell.
- Everything after the filters uses only the kept cells: the RNA and protein agreement, normalization, clustering, `anzu.h5mu` and the exports.

To bring cells back, change the filter settings and run again (section 9); only the steps from the filters on rerun.

### Structures

Only when sections have structures. [Structures and curation](structures.md) explains each choice in full. Check in this order:

- **The region maps:** the stained region (the tissue where the stain was acquired) should match the stain. Cells closer to unstained tissue than to any structure are censored, because a structure could lie just outside the stained region.
- **The intensity histogram and the sensitivity table:** where the threshold falls, and how the number of structures changes with a lower or higher one. If it changes strongly, choose the threshold by looking at the galleries.
- **The galleries:** the structures at full resolution, with their outlines, and the objects that were left out, per reason. Look for debris and folds taken for structures, and for real structures that were missed or hollowed out.
- **The distance map and the cell density by distance:** the number of cells per mm² of stained tissue at each distance. Far fewer or more cells next to the structures is worth knowing before comparing cell types there.

### RNA and protein agreement

For each marker pair: do cells with transcripts of the gene have more of the protein? Two views:

- **Fold over chance:** the overlap between RNA-positive cells and the same number of top-protein cells, as a multiple of the overlap expected by chance, with bootstrap confidence intervals. Above 1 means agreement.
- **Percentiles by transcript count:** the protein percentile of cells with 0, 1, 2, or 3 or more transcripts. With agreement, the percentile rises with the count.

A pair needs at least 20 RNA-positive cells per section (`agreement.min_rna_positive`). A pair that does not agree can mean a registration error, an antibody that does not stain as expected, or a gene with too few transcripts; the other pairs and the registration section help tell these apart.

### Clustering

RNA and protein are clustered separately and then together. The default joint method (`integration.joint: refine`) keeps the clusters of one modality (the anchor) and lets the other modality split a cluster only when the split is stable under subsampling and appears in several sections. The report shows:

- **UMAPs** of each clustering, colored by cluster and by section. Sections that separate point to differences between sections rather than biology.
- **Stability of the clusters:** whether each clustering comes back with another random seed. When it is marked unstable, the cells do not form clear groups in that modality, so do not draw conclusions from its single clusters ([methods.md](methods.md), section 6).
- **Contingency tables:** how the RNA, protein and joint clusters overlap.
- **The refinement table:** per cluster, whether it was split, how stable the split is, which features drive it, and otherwise why not.
- **Subcluster maps:** each subcluster against the rest of its cluster, per section. A subcluster that lies in rectangular blocks follows the acquisition tiles and is flagged as a suspected tiling artifact; check its driving channels in the channel section.
- **Marker heat map** per joint cluster, and the joint clusters in the tissue.

Other joint methods ([WNN](https://satijalab.org/seurat/articles/weighted_nearest_neighbor_analysis), concatenated principal components and [MOFA+](https://biofam.github.io/MOFA2/)) are settings, and are compared in [methods.md](methods.md), section 7.

### Proximity to structures

Only when sections have structures. Per cluster and per gene, the report shows how common it is at each distance from the structures, relative to the whole stained region ([Proximity to structures](proximity.md)):

- **Relative density** of 2 at some distance means twice as many of these cells per mm² as on average. Compare a cluster's line with the dashed line for all cells: where it runs above it, the cluster makes up a larger share of the cells.
- **Relative share** of 2 for a gene means that it makes up twice its usual share of all transcripts. Transcripts are counted at their own position, without cell segmentation.
- **Thin lines are donors**, the thick line is all donors together. Trust a pattern more when the donors agree.

These figures describe the data and are not statistical tests. Distance also follows the anatomy: tissue far from plaques may be another brain region, such as white matter, with other cell types. The first 50 to 100 µm are less affected by this than the curves further away.

## 9. Change settings and rerun

A first run usually leads to a few decisions. Make them in the configuration and run `anzu run study.yaml` again; only the affected steps rerun.

- **Exclude channels** that show tiling on their map, are saturated or have no signal and that do not agree with their gene: add them to `channels.exclude`.
- **Measure a channel in another compartment**, for example a nuclear marker in the nucleus: `channels.analysis_compartment`.
- **Choose the anchor modality** of the refinement when the default (the modality with more features) does not fit your question: `integration.refine.anchor: rna` or `protein`.
- **Dim markers:** with `integration.refine.mode: markers`, the protein modality splits clusters by positive and negative marker calls instead of sub-clustering, which suits channels with few bright cells. A control channel imaged with the same dye can serve as the negative reference (`integration.refine.controls`).
- **Sections that separate** in the UMAPs within what should be the same cell types, for example sections from different Xenium runs: correct the RNA, the protein or both with Harmony (`rna.batch_correction: harmony`, `protein.batch_correction: harmony`; needs the harmony extra). [methods.md](methods.md), section 5, explains when this helps and when it does not.
- **Structures that were missed or are not real:** change the `threshold` of that structure name under `structures.settings`, or `min_area_um2` for small specks. Large, elongated and ring-shaped objects are flagged but kept; `flag_actions` can censor or remove them when they are not what you study, for example vessel walls in an amyloid stain. Single objects can be corrected with a curation file or in QuPath ([Structures and curation](structures.md)).
- **A closer look at one region:** `anzu overlay study.yaml --sample S1 --center 2500 1800 --channel CD45 --gene PTPRC` draws the images, outlines and transcripts of a 150 µm square around a point (coordinates in µm, as in the report's maps).

## 10. Continue in R or Python

With `export.formats: [seurat, spatialdata]`, the run writes a Seurat object (`anzu_seurat.rds`) and a SpatialData store (`anzu_spatialdata.zarr`) of the cells that pass every filter, with both modalities, all clusterings, the outlines, the cell positions and, with structures, each cell's distance to them. The distances are columns of the cell table (for example `plaques_dist_um`, in µm); leave out the cells with `plaques_censored` true when you use them. [exports.md](exports.md) describes every output file and how to load and plot it in R and Python.

## Other platforms

anzu has been developed and tested on Xenium with CODEX. Other protein imaging platforms registered to Xenium in the same way should work, but each may have its own conventions for channel names, bit depth, zero values or background. One such convention is already handled: the protein channels of Xenium Protein runs ([methods.md](methods.md), section 2). Check `anzu inspect` and the channel section of the report carefully on a new platform, and report problems as issues on the repository.
