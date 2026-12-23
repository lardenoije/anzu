# Outputs and exports

This page describes what a full run writes, and how to continue the analysis in R (Seurat) or Python (SpatialData, scanpy, muon). Coordinates are always in micrometers (µm) in the reference frame, which is the Xenium image's, or the protein image's for a sample without transcriptomics: origin at the top-left corner, x to the right, y down.

## The full run

```bash
anzu run anzu.yaml
```

`anzu run` runs inspect, qc-registration, quantify, qc, structures, agreement, integrate and proximity in that order, then the exports listed under `export.formats`, then rebuilds the report. Each step can also be run on its own (`anzu quantify anzu.yaml` and so on).

A step is skipped when nothing it depends on has changed since its last run:

- the settings it reads, including those of the steps before it (a changed quantification setting also reruns qc, agreement and integrate);
- the input files, compared by name, size and modification time (not by content, which would mean reading whole-slide images on every run);
- the anzu version.

A step also reruns when it never ran, a check failed last time, its main output is missing, or a step whose outputs it reads reruns (or ran by itself after it). So does a step that was stopped while it changed its results, also when you restore the earlier settings. structures also reruns when a mask, label image or outline file that a later step reads was edited or deleted ([files you edit](structures.md#files-you-edit-in-the-output-folder)), and integrate when `anzu.h5mu` is damaged. When a step finds the damage only while it reads the file, after the plan was made, the current run may stop at a step that needs the file, and the next run makes it again. When you remove every structure from the configuration, the exports made with the distances to them rerun too. `--force` reruns everything, and `--from STEP` reruns that step and every step after it. The plan is printed before anything runs, and the report's run summary shows what ran, what was skipped and why.

Each step runs in its own process, so a finished step's memory goes back to the system before the next step starts, and each step's peak memory in `run.json` and the report is its own. The run stops at the first step with a failed check; that step's messages and the report say why.

When an input is missing, for example because a drive is not connected, `anzu run` stops at inspect and the results stay as they are. A step run on its own also stops, when its earlier results hold the sample or structure whose input is missing: going on would delete results that cannot be made again without the input. Connect the drive and run the step again, or remove the sample from the configuration to continue without it. The Seurat export, and the SpatialData export without images, need only the output folder.

`anzu report anzu.yaml` rebuilds `report.html` from the outputs already in the folder, without running anything.

## Files in the output folder

| File | Content |
|---|---|
| `anzu.h5mu` | The main result (MuData): RNA and protein, every clustering, embedding (PCA, UMAP) and graph. Written by integrate. |
| `report.html` | The report: one self-contained file with every figure. |
| `run.json` | Versions, the full configuration with defaults, and per step its time, peak memory, worst finding and fingerprint; `last_run` records the last `anzu run`. |
| `tables/cells.parquet` | One row per cell: keys, centroids, areas. |
| `tables/cells_qc.parquet` | Quality control values and filter results for every cell: one true/false column per filter, and `keep` for cells that pass them all. Only kept cells are in `anzu.h5mu` and the exports. |
| `tables/boundaries.parquet` | Cell and nucleus outlines (GeoParquet, µm). |
| `tables/protein_<stat>.parquet` | Protein values per cell, compartment and channel. |
| `tables/*.csv` | Per-check tables: registration, channels, filters, agreement, clustering comparison, refinement, structure regions, structure thresholds and their sensitivity. |
| `tables/stability_clusterings.csv`, `tables/stability_clusters.csv` | How well the clusters come back with other random seeds, per clustering (ARI) and per cluster (overlap with the most similar cluster of each repeat: mean and lowest). See [Methods](methods.md), section 6. |
| `tables/structures.parquet` | Every structure object found, kept or removed, one row each: `structure_id` (`<sample_id>:<name>_<number>`, numbered in raster order), pixel area and filled area in µm², hole fraction, axis ratio, distance to the tissue edge (capped at 50 µm), centroid in µm, mean and maximum background-corrected intensity, the fraction in the tissue, the polygon area of kept outlines, `flags` (every flag of the object, joined by `;`, empty when none, whatever its role: `below_min_area`, `tissue_edge`, `too_large`, `elongated`, `vessel_like`), the `decision` (the flags whose action set its role, or `kept`), the vessel-like flag, the `role` (`kept`, `censoring` or `removed`; see [Structures and curation](structures.md)), the curation action applied (`curated`), and the number of cell centroids inside the object (`n_cell_centroids`) with its ratio to the number expected at the tissue's cell density (`cell_centroid_ratio`; small objects that sit on cells more often than chance may be signal inside cells). `kept` is `role == "kept"`. Written by structures. |
| `tables/structure_distances.parquet` | One row per cell (every cell with an outline, also cells removed by the filters) and structure name, keyed by `cell_key`: `dist_um` (cell outline to the nearest structure outline, 0 when they touch or overlap), `centroid_dist_um` (cell centroid to that outline, 0 inside a structure), `nearest` (the ID of the nearest structure), `nearest_area_um2` and `nearest_flags` (that structure's pixel area and flags, for filtering later), `in_stained_region` (whether the centroid lies where the stain was acquired; distances only mean something there), `censor_dist_um` (cell centroid to the nearest unstained tissue or censoring object, on the 1.7 µm mask grid; 0 inside, infinite when nothing censors), `censored` (`censor_dist_um` is below `centroid_dist_um`: unstained tissue or a censoring object is closer than the nearest structure, so a structure could lie nearer: the distances are an upper bound, and censored cells should be left out of analyses of the distances) and both distances measured on the label image (`raster_dist_um`, `raster_centroid_dist_um`, up to `distance_check_um`), which check the polygon distances. Missing when a sample has no structures or a cell's outline is degenerate. Written by structures. |
| `tables/structure_density.csv` | Cell density by distance to the nearest structure, per sample, structure name and band: `band` (`inside`, `<lo>-<hi>`, `><last>`), `lo_um`, `hi_um`, `area_mm2` (stained tissue at that distance, without tissue closer to unstained tissue or a censoring object than to a structure), `n_cells` (cells in the stained region that are not censored, by centroid distance), `density_per_mm2`, `density_se` (Poisson) and `relative_density` (divided by the overall density of the same region: all bands together). Bands from `density_bands_um`; a cell exactly on an edge counts in the band that starts there (on the last edge, in the last band before `><last>`). When the first edge is above 0, the cells and the tissue at a distance above 0 and below it are in no band and not in the overall density, and the structures step warns with the number of cells per sample and structure name. Written by structures. |
| `tables/structure_density_curve.csv` | The same density as a smooth curve: the ratio of kernel density estimates of the cells and of the area, per 0.5 µm (`distance_um`, `density_per_mm2`, `relative_density`); missing where too little tissue lies at that distance. It starts at 0 whatever the first edge of `density_bands_um`, and `relative_density` divides by the same overall density as the bands. Written by structures. |
| `tables/proximity_curves.parquet` | Relative density and relative share of each cluster and each gene's transcripts by distance to the nearest structure, every 2 µm, per sample, donor and all donors together. See [Proximity to structures](proximity.md). Written by proximity. |
| `tables/proximity_summary.csv` | Per cluster or gene and per sample, donor and all donors: counts, density, and the log2 relative density and share at the structures' edge and inside them, with the agreement between donors: the number of donors with enough tissue (`n_units`, `n_units_inside`), higher or lower at the edge (`n_higher`, `n_lower`), with enough tissue but no cells or transcripts there (`n_zero_edge`, `n_zero_inside`) and without any in the whole region (`n_absent`). The last column, `note`, explains zeros and NaN values in words. See [Donors without cells near the structures](proximity.md#donors-without-cells-near-the-structures). Written by proximity. |
| `tables/structure_intensity_histogram.csv` | The histogram of the background-corrected intensity of the stained tissue that the thresholds are computed from (`bin_start`, `bin_end`, `count`), per sample and structure name. Written by structures. |
| `structures/curation/<sample>_<name>.csv` | Curation template: every object with `structure_id`, `segmentation` (fingerprint of the segmentation), `role`, `decision`, `flags`, `curated`, area, centroid and an empty `action` to fill in (`keep`, `censor` or `remove`). A template you edited is kept on the next run; see [Structures and curation](structures.md#files-you-edit-in-the-output-folder). Written by structures. |
| `structures/editing/<sample>_<name>.geojson` | The kept structures (class `<name>`), the censoring objects (`<name> censoring`) and the stained region (`stained region`) as annotations, in pixels of the reference image and with classes as QuPath writes them, for editing (for example in QuPath) and reading back with `polygon_units: reference_px`. Written by structures. |
| `structures/<name>.geojson` | Outlines of the kept structures of one name for all samples, as polygons (with holes) in µm of each sample's reference frame, with `structure_id`, `sample_id`, areas, `vessel_like` and `intensity_mean`. Written by structures. |
| `structures/masks/` | One OME-TIFF per sample and structure name with the masks of the tissue, the stained region (where the structure's stain was acquired), the unstained tissue, everything that censors distances (the unstained tissue that censors and the censoring structures) and the censoring structures alone. Pixel size in the metadata; pixel (0, 0) is the top-left corner of the reference frame. `<sample>_<name>_labels.ome.tif` holds the kept structures as labels (the number in their ID) at the segmentation pixel size. Written by structures. |
| `structures/written_files.json` | The files the structures step wrote (its figures too), with a checksum, and which file holds the current version of each output. A rerun only deletes files listed here that did not change; when a file you edited has the usual name, the current version has `_new` in its name. See [Files you edit](structures.md#files-you-edit-in-the-output-folder). Written by structures. |
| `cells/` | For samples without transcriptomics: the cell outlines read from the configured file (`<sample>.parquet`, in the form of `tables/boundaries.parquet`) and their comparison with the nuclear stain (`<sample>.json`), kept so later steps need not read the file again. |
| `figures/` | Every report figure as PNG and SVG. Maps and image crops have a scale bar (`figures.scale_bar`), drawn to the data, so it stays correct when the SVG is resized. |
| `anzu_seurat.rds` | Seurat export (optional). |
| `export/seurat/` | The Seurat export's inputs and a copy of the R script. |
| `anzu_spatialdata.zarr/` | SpatialData export (optional; a folder). |

### The MuData file

```python
import mudata as md
import scanpy as sc

mdata = md.read_h5mu("anzu.h5mu")
rna, protein = mdata["rna"], mdata["protein"]
rna.layers["counts"]  # raw counts
rna.X  # normalized: log1p(counts / size factor)
protein.X  # normalized protein values used for clustering
protein.layers["mean_nucleus"]  # raw means per compartment: mean_cell, mean_nucleus, mean_cytoplasm
mdata.obs["joint_cluster"]  # the main joint clustering
rna.obs["leiden"], protein.obs["leiden"]  # each modality on its own
```

When samples have structures, the cell table also has, per structure name, `<name>_dist_um`, `<name>_centroid_dist_um`, `<name>_nearest`, `<name>_nearest_area_um2`, `<name>_nearest_flags`, `<name>_in_stained_region`, `<name>_censor_dist_um` and `<name>_censored` (see `tables/structure_distances.parquet` above). They are missing for cells of samples without that structure, and are in the Seurat metadata and the SpatialData tables too. `anzu structures` replaces these columns in an existing `anzu.h5mu` (the rest of the file stays as it is), so changing the structures does not rerun the clustering; rerun the exports afterwards (`anzu run` does this).

Each modality holds the cells that have it. When some samples have no protein image, `protein` holds the cells of the other samples only, and the joint clusterings and embeddings (`joint_cluster`, `X_umap_wnn`, ...) are missing (NaN) for the cells without protein. In a run without any protein image there is only `rna`, and no joint clustering; in a run without transcriptomics there is only `protein`.

The scaled RNA values (each gene centered and divided by its standard deviation) are not stored, because centering turns the sparse matrix into a dense one: for a whole section that is most of the file. They take seconds to recompute:

```python
scaled = rna.copy()
sc.pp.scale(scaled, max_value=10)  # the same scaling anzu used before principal component analysis
```

The file is written with gzip compression, which every reader of HDF5 files supports.

### The outlines table

```python
from anzu.outlines import read_outlines

cells = read_outlines("tables/boundaries.parquet", sample_id="S1", kind="cell")
```

or, without anzu, `geopandas.read_parquet(...)`. In R: `sf::st_read("tables/boundaries.parquet")` (or `sfarrow::st_read_parquet`). Columns: `cell_key`, `sample_id`, `cell_id`, `kind` (`cell` or `nucleus`), `degenerate` (outlines with fewer than three distinct points or no area; kept as empty polygons) and `geometry`. The coordinate reference system is empty, because the coordinates are µm on the tissue, not a map projection.

## Exports

Both exports contain the cells that pass every filter, with the values anzu computed; neither recomputes anything. Choose them in the configuration:

```yaml
export:
  formats: [seurat, spatialdata]   # written by anzu run after integrate
  images: none                     # SpatialData images: none, lowres or copy
  image_um: 4.0                    # pixel size for lowres images, in µm
  rscript: Rscript                 # command that runs R
```

or write one on request: `anzu export anzu.yaml --to seurat` (or `--to spatialdata`; both can be given).

### Seurat (R)

anzu writes one `.h5ad` file per modality and the outlines to `export/seurat/`, and runs the bundled script `anzu_to_seurat.R`, which reads them with [anndataR](https://bioconductor.org/packages/anndataR/) and builds a Seurat object. The same object works in Seurat 5 and Seurat 6: both use SeuratObject 5, and the export was tested with Seurat 5.5.0 and 6.0.1. The script needs these R packages:

```r
install.packages("Seurat")
install.packages("BiocManager")
BiocManager::install(c("anndataR", "rhdf5"))
```

If R is not found, anzu still writes the inputs and prints the command, so the object can be built later or on another machine:

```bash
Rscript export/seurat/anzu_to_seurat.R export/seurat anzu_seurat.rds
```

What the object holds:

| Part | Content |
|---|---|
| Cells | Named by cell key, `<sample_id>:<cell_id>` |
| Assay `RNA` | `counts` (raw) and `data` (normalized, as in `anzu.h5mu`) |
| Assay `protein` | `counts`: the raw mean of each channel in the compartment it was normalized from; `data`: normalized values; `mean_cell`, `mean_nucleus`, `mean_cytoplasm`: raw means per compartment |
| Metadata | The cell table: sample, QC values, centroids, and every clustering as a factor (`rna_leiden`, `protein_leiden`, `leiden_refined`, `leiden_concat`, `joint_cluster`, and `leiden_wnn` when weighted nearest neighbors (WNN) ran). `Idents()` is `joint_cluster`, or without a joint clustering `rna_leiden`, or without RNA `protein_leiden`. Cells outside a clustering (see below) have `NA`. |
| Reductions | `pca`, `umap` (RNA), `protein_pca`, `protein_umap`, and joint ones such as `concat_pca` or `wnn_umap` |
| Graphs | `RNA_connectivities`, `RNA_distances`, `protein_connectivities`, `protein_distances` (and `wnn_connectivities`) |
| Fields of view | One per sample, `fov_<sample>`, with `centroids` (the default for plots), `segmentation` (cell outlines) and `nucleus` (the largest nucleus outline of each cell) |

When only some samples have a protein image, the `protein` assay and its reductions hold the cells of those samples only, and the joint reductions the cells that have both modalities; in the graphs, the other cells have no neighbors. The same holds for the `RNA` assay when some samples have no transcriptomics. Seurat 5 allows an assay with fewer cells than the object; `saveRDS()` and `subset()` work as usual. Seurat's functions use the cells of the default assay, so before you plot or select a sample without transcriptomics, set `DefaultAssay(obj) <- "protein"`. An assay that no sample has is absent.

Seurat does not allow underscores in feature names and replaces them with dashes, with a warning; a protein channel `CD45_RO` becomes `CD45-RO`.

Typical next steps:

```r
library(Seurat)
obj <- readRDS("anzu_seurat.rds")

ImageDimPlot(obj, fov = "fov_S1", group.by = "joint_cluster")   # clusters on the tissue (centroids)

# Outlines are best on a region: for a whole section, the borders hide the colors.
obj[["zoom"]] <- Crop(obj[["fov_S1"]], x = c(2000, 2300), y = c(3000, 3300), coords = "tissue")
ImageDimPlot(obj, fov = "zoom", group.by = "joint_cluster", boundaries = "segmentation",
             border.color = "white", border.size = 0.1)
DimPlot(obj, reduction = "umap", group.by = "rna_leiden")
FeaturePlot(obj, features = "protein_CD45", reduction = "umap")   # protein assay feature
DefaultAssay(obj) <- "protein"
VlnPlot(obj, features = "CD68", group.by = "joint_cluster")
LayerData(obj, assay = "protein", layer = "mean_nucleus")[1:5, 1:5]
```

The coordinates are in µm with y down, as everywhere in anzu. Seurat 6 draws the fields of view that way, so `ImageDimPlot` shows each section as anzu's report and Xenium Explorer do. Seurat 5 draws the same object upside down (y up); the coordinates, and `Crop`, are the same in both versions.

### SpatialData (Python)

`anzu_spatialdata.zarr` holds, per sample, a coordinate system named after the sample (µm, reference frame):

- tables `rna` and `protein` (those the run has): one row per cell, with the cell table in `obs` (every clustering, QC values, centroids); each row annotates its cell's outline through `region` (`<sample>_cells`) and `instance_key` (the cell key);
- shapes `<sample>_cells` (indexed by cell key) and `<sample>_nuclei`, and `<sample>_<name>` with the kept outlines of each structure name (indexed by structure ID);
- images, depending on `export.images`.

```python
import spatialdata as sd

sdata = sd.read_zarr("anzu_spatialdata.zarr")
sdata  # lists every element and coordinate system
rna = sdata.tables["rna"]  # AnnData; rna.obs["joint_cluster"] and so on
cells = sdata.shapes["S1_cells"]  # GeoDataFrame of cell outlines in µm
```

To draw it, [spatialdata-plot](https://spatialdata.scverse.org/projects/plot/) (installed separately: `pip install spatialdata-plot`) works with these elements, and [napari-spatialdata](https://spatialdata.scverse.org/projects/napari/) opens the store interactively.

#### Images

Images are left out by default (`export.images: none`): copying a whole-slide image takes tens of gigabytes and a long time, while most analyses need only the tables and outlines. A SpatialData store cannot refer to an image file outside it, so there are two other options:

- `lowres`: the Xenium DAPI and every protein channel from the images' own pyramid level closest to `export.image_um` per pixel (4 µm by default). Small, and enough to see the tissue and the clusters on it. The pixel size used is in the report.
- `copy`: full resolution, written as a pyramid. For a 16-channel whole slide this is tens of gigabytes.

Images are placed with the same transforms anzu used for quantification (the reference grid, or the affine matrix from the configuration), so they line up with the outlines.

To work with the full-resolution images after loading an export without them, add them from the original files. anzu reads them lazily (nothing is loaded or copied until it is needed) and places them like the outlines:

```python
import spatialdata as sd
from anzu.export import add_images

sdata = sd.read_zarr("anzu_spatialdata.zarr")
add_images(sdata, "anzu.yaml")  # every sample; or samples=["S1"]
# adds S1_dapi and S1_protein (channels named as in anzu), lazily from the TIFF files
```

The images now behave like any other element (for example in napari or spatialdata-plot), as long as the original files stay where the configuration says. To store an image in the export itself, which copies it:

```python
sdata.write_element("S1_protein")
```

Without anzu, the same can be done with spatialdata directly. This example assumes the protein image is on the Xenium pixel grid (`placement: reference_grid`); for an image placed with an affine matrix, use `Affine` with that matrix instead of `Scale`:

```python
import dask.array as da
import tifffile
import zarr
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale

store = tifffile.imread("protein.ome.tif", aszarr=True, series=0, level=0)
pixels = da.from_zarr(zarr.open_array(store, mode="r"))  # (channels, y, x), read lazily
pixel_um = 0.2125  # the Xenium pixel size of this run
sdata.images["S1_protein"] = Image2DModel.parse(
    pixels,
    dims=("c", "y", "x"),
    c_coords=["DAPI", "CD45", "CD68"],  # the image's channel names, in order
    scale_factors=[2, 2, 2, 2],  # a pyramid, for fast viewing
    transformations={"S1": Scale([pixel_um, pixel_um], axes=("x", "y"))},
)
```

The pixel size and channel names are in the report's Inputs section.
