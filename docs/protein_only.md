# CODEX on its own

This page shows how to analyze a CODEX/PhenoCycler image, or another multiplexed protein image, without Xenium data. You need the image and the outlines of its cells, for example from [QuPath](https://qupath.github.io). anzu measures every channel in every cell, checks the channels and the cells, clusters the cells of all sections together, and writes the same report and exports as for paired data. With [structures](structures.md), it also measures distances from cells to them.

What is different from a run with Xenium data:

- The protein image itself is the reference: coordinates are in µm from its top-left corner, x to the right and y down. No registration is needed.
- The cells come from a file. anzu does not segment cells.
- Steps that need transcripts do not run: the registration check, the comparison of RNA and protein, and the joint clustering. The report lists them in one line.

To see a complete run first, `anzu example anzu_example --protein-only` writes two small synthetic sections, and `anzu run anzu_example/anzu.yaml` analyzes them in less than a minute.

## 1. Get the cells from QuPath

Open in QuPath **the same image file** that anzu will read. QuPath gives coordinates in pixels of that image, so outlines made on a cropped, rotated or downsampled copy do not fit.

1. Set the image type to fluorescence, and draw an annotation around the tissue.
2. Detect the cells, for example with *Analyze > Cell detection > Cell detection* on the DAPI channel. It finds nuclei and grows each into a cell (the cell expansion setting). Segmentations from QuPath extensions work as well, as long as the result is cells or detections.
3. Check the result on the image in a few regions: dense tissue, sparse tissue and the tissue edge. Everything anzu measures depends on these outlines.
4. Export them with *File > Export objects as GeoJSON*. Export all objects, and leave out the measurements: anzu does not use them, and the file becomes much smaller. A compressed file (`.geojson.gz` or `.zip`) is fine.

anzu uses the cells in the file, with their nucleus outlines, and ignores the annotations. A file without cells is read as detections, and without those as annotations.

**Cell IDs.** anzu uses QuPath's own object IDs (QuPath 0.4 and later). They stay the same when you export the same cells again, and change when you detect the cells again. Files without IDs get numbers in file order, and the report says so. When only some cells have no ID, the other cells keep theirs, and the cells without one get the IDs `no_id_1`, `no_id_2` and so on in file order. The report says how many. These new IDs, like the numbers, can change when you export the file again.

## 2. Other sources of cells

- **GeoJSON from another program**: one polygon per cell. The ID is read from the feature's `id` or from a `cell_id` property. Nuclei can be given as a second file (`nucleus_polygons`); each nucleus belongs to the cell it lies in. For coordinates in µm instead of pixels, set `units: um`.
- **Label images (masks)**, as [Cellpose](https://github.com/MouseLand/cellpose) and many other segmentation tools write them: a TIFF of exactly the image's size, 0 for background and a different whole number for each cell, which becomes its ID. Nuclei can be given as a second mask (`nucleus_mask`); their numbers need not match those of the cells. When a cell consists of separate parts, the largest is used, and holes are filled.

Without nucleus outlines, anzu measures whole cells only, and channels cannot be analyzed in the nucleus or the cytoplasm.

## 3. Write the configuration

```yaml
project: CODEX, two sections
output_dir: /path/to/anzu_output

samples:
  - id: S1
    protein:
      image: /path/to/S1_codex.ome.tif
      nuclear_channel: DAPI                 # needed for the check below
    cells:
      polygons: /path/to/S1_cells.geojson   # exported from QuPath
  - id: S2
    protein:
      image: /path/to/S2_codex.ome.tif
      nuclear_channel: DAPI
    cells:
      mask: /path/to/S2_cells.tif           # a label image instead
      nucleus_mask: /path/to/S2_nuclei.tif  # optional

channels:
  exclude: [Blank1, Blank2]                 # channels left out of every analysis

export:
  formats: [seurat, spatialdata]
```

There is no `transcriptomics` block, and `reference` and `placement` can be left out. Channel names, channels to exclude and analysis compartments work as in the [tutorial](tutorial.md#5-write-the-configuration). Images without a pixel size in their metadata need `protein.pixel_size_um`. Images of structures must be registered to the protein image.

## 4. Check that the outlines fit the image

```bash
anzu inspect study.yaml
```

Outlines in the wrong units, or drawn on another version of the image, still cover pixels, so their intensities would look plausible. anzu therefore compares the outlines with the nuclear stain before it measures anything. In 40 small windows spread over the cells, it draws the nuclei (or, without nucleus outlines, the middle of each cell) and computes the correlation with the stain, where the outlines are and after moving them by up to 15 µm in every direction:

- **Outlines that belong to the image** have a clear correlation, highest where they are. It is about 0.9 in the synthetic example, and lower in real tissue, where stains are uneven and nuclei overlap.
- **Outlines that belong to something else** have a correlation near 0. Below `qc.ids.outline_fit_min_correlation` (0.1) the check fails and the run stops. When the outlines do fit with the other unit, the message says which to set.
- **Displaced outlines** fit better after moving them. anzu warns above 1.5 µm (`outline_shift_warn_um`) and fails above 3 µm (`outline_shift_fail_um`).

The check cannot tell how good the segmentation is: it does not count missed, merged or split cells. Look at a few regions yourself:

```bash
anzu overlay study.yaml --sample S1 --center 2500 1800 --size 100 --channel CD45
```

The first inspection reads the outlines, which takes longer for large files. The result is kept in `cells/` in the output folder and read from there until the file, the image or the settings change.

## 5. Run anzu and read the report

```bash
anzu run study.yaml
```

The report sections are those of the [tutorial](tutorial.md#8-read-the-report), without the RNA parts. Points that matter more without RNA:

- **Channels.** There are no genes to check a channel against, so the channel section is the only automatic check. Look at the maps of every channel before you trust a cluster that it defines.
- **Tissue.** The tissue is found on the nuclear stain of the protein image, which is often dimmer than the DAPI of Xenium. Check the orange line on the first channel map. When anzu warns that little or sparse tissue was found, use the value for `structures.tissue.close_um` that it suggests. Without a warning there can still be small holes where nuclei are far apart. Look for them in the map of the tissue in the structures section if you measure densities near structures: a hole counts as no tissue, so the density around it comes out too high. A somewhat larger `close_um`, for example 35 instead of 25, fills many of them. With the tissue found well, the channel checks give nearly the same result as for the same image analyzed together with Xenium data; channels close to a threshold can differ ([methods.md](methods.md), section 3).
- **Cell filters.** Only the protein filters apply: cells without protein pixels, and the cells with the highest total intensity (1% by default), which are often artifacts such as antibody aggregates.
- **Clusters** are made from the protein channels only (`protein_leiden` in the exports). They depend strongly on which channels are included: exclude channels without signal, and structural channels that vary by tissue region rather than by cell type. Check the table "Stability of the clusters" before you use them: with few or dim channels the cells often do not form clear groups, and the clusters then change with the random seed.

## 6. Sections with and without Xenium data in one run

Sections of both kinds can be in one configuration: give each section the blocks it has. The protein values of all sections are clustered together. anzu then warns that the cells come from different segmentations (Xenium's and the outline files'), because the size of the outlines affects mean intensities. Check in the report that the protein clusters do not simply separate the two kinds of sections.

To use your own segmentation for a section that does have Xenium data, import it into the Xenium folder with [Xenium Ranger](https://www.10xgenomics.com/support/software/xenium-ranger/latest) (`import-segmentation`), which also assigns the transcripts to the new cells.
