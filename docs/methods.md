# Methods and design choices

This page explains what anzu does at each step, why, which kind of data each method was designed for, and the limitations. anzu packages a workflow from existing tools; where a step is anzu's own heuristic rather than a published method, this page says so. References are listed at the end (checked 23/11/2026).

## 1. The data anzu is designed for

anzu links 10x Genomics Xenium imaging-based spatial transcriptomics (Janesick et al. 2023) with multiplexed protein imaging (for example CODEX/PhenoCycler; Goltsev et al. 2018) of the **same tissue section**, cell by cell. The two modalities differ in ways that shape every later choice:

| | RNA (imaging-based transcriptomics) | Protein (multiplexed immunofluorescence) |
|---|---|---|
| Features | a targeted panel, hundreds to a few thousand genes | tens of channels |
| Values per cell | counts; sparse (many zeros, often tens to a few hundred counts per cell) | mean intensities; continuous, rarely exactly zero inside the scanned area except in dim 8-bit channels |
| Technical structure | detection efficiency differs between genes and cell types | instrument background, limited dynamic range (8-bit images), tile seams from stitched acquisition, regional staining gradients |
| Same section, second assay | | protein imaging after the transcriptomics run can give weaker or less even staining |

Neither modality can be assumed to be the reliable one. anzu therefore measures quality first (sections 3 and 4), keeps the modalities apart until the joint step (section 7), and lets the user decide which modality leads.

## 2. Protein quantification

Per cell and channel, anzu computes the mean, standard deviation, saturated-pixel fraction and (optionally) the median, in three compartments: whole cell, nucleus, and cytoplasm (the cell minus its own nucleus). A pixel belongs to a cell when its center lies inside the cell outline, outlines are mapped into the protein image's own pixel grid (the image is never resampled), and tiles are planned so that every cell is measured whole, which makes results independent of the tile size. This is a standard pixel-in-polygon measurement written for this layout; during development it was checked against QuPath's measurements on the same outlines.

**Cell outlines from a file.** Without Xenium data, the cells come from a GeoJSON file or a label image, and anzu first checks that they belong to the image: the correlation between the nuclear stain and the drawn nuclei, in small windows, where the outlines are and after moving them in every direction ([CODEX on its own](protein_only.md), section 4). This check is anzu's own heuristic, a form of template matching by normalized cross-correlation. Its default thresholds are starting points; weak or uneven nuclear stains give lower correlations.

**Xenium Protein images.** Xenium runs with protein (Xenium Onboard Analysis, XOA, 4.0 and later) store the protein channels in the Xenium morphology image, next to DAPI and the cell boundary stains. 10x processes the protein channels before writing them (10x Genomics, protein algorithms):

- it subtracts an autofluorescence background measured in separate imaging cycles;
- it adds an offset of 100 to every pixel, so that pixels darker than the background keep a positive value;
- it sets pixels with saturated autofluorescence to 0, because the subtraction cannot correct them.

So in these channels 0 means "no value", and 100 means "equal to the background". anzu treats them that way: zero pixels are left out of every statistic of the channel, and 100 is subtracted from the others. The means are then intensities above the autofluorescence background and can be negative. On the public 10x Genomics Xenium Gene and Protein test set (human kidney, 358 cells; the "tiny" example dataset), these means are about one tenth of 10x's own per-cell protein values in `cell_feature_matrix.h5`, with a Pearson correlation of 0.98 for VISTA (cells with a 10x value of 20 or more). The pixel counts and cell areas stay those of the outlines. The quantification step reports per channel the share of cell pixels that were left out.

anzu applies this only to the channels listed in the Xenium folder's `protein_panel.json`, because the other channels in the same file (DAPI, boundary stains) are not background-subtracted. In other images, such as 8-bit CODEX exports, 0 is an ordinary intensity, so this is never applied to them. By default (`protein.xenium_protein: auto`) it applies when the protein image lies inside the Xenium output folder. `on` also applies it to a copy of the image elsewhere, and `off` turns it off. The inspect step lists the channels it applies to. The channel checks (section 3) handle these channels the same way.

## 3. Channel quality control (QC)

For every protein channel and section, anzu reports saturation, the share of zero pixels, the number of intensity levels used, cell signal, background (off tissue, a low tissue percentile, or drawn regions), signal over background, tile seams relative to the cell signal, and tissue without protein data. Channels are flagged fine, low-signal, saturated or suspected tiling. The seam measure (steps in a block-mean intensity map across tile lines, compared with the spread of cell means) and the flag thresholds are **anzu's own heuristics**; the report shows the underlying numbers and maps so users can judge them.

**Suspected tiling.** The tissue, without the 20 µm along its edge, is reduced to blocks of 20 µm, and for every row and column line between blocks anzu measures the step in brightness across it, minus the steps on the lines next to it, so that staining that changes gradually does not count. Steps that keep their sign over a window of 300 µm, such as the edge of an acquisition tile, remain; noise and curved biological edges average out. The seam size is how far the strongest lines (97th percentile) stand out from a typical line. The flag compares it with the cell signal (`qc.channels.tiling_ratio_warn`). The threshold was chosen by comparing the measure with the visible stripes and blocks in the channel maps of a few sections, so it is a starting point. The flag is a suspicion: a straight anatomical border can also raise the measure, and weak seams can stay below the threshold, so confirm it on the map.

**Finding the tissue.** The background, the zero and saturation shares, the seams and the share of tissue without data all depend on knowing where the tissue is. anzu finds it on the reference DAPI (Otsu's threshold on the smoothed, log-transformed stain, then closing the gaps between nuclei) with the same mask, and the same settings (`structures.tissue`), as the structures step. The reference DAPI is the Xenium image's, or for a sample without Xenium data the protein image's own:

- The two stains differ. The DAPI of a CODEX image is often dimmer and has fewer intensity levels than that of Xenium, for example because it was scanned after the Xenium run or exported in 8 bits. A mask that closes only small gaps between nuclei then keeps little more than the nuclei and the dense layers, and takes the rest of the tissue for background. The gaps that are closed by default (`close_um`, 25 µm, so gaps up to 50 µm) are wide enough to make the two masks nearly the same.
- The same protein image therefore gives nearly, but not exactly, the same channel checks with and without Xenium data. Values at the tissue edge differ slightly, and a channel close to a threshold can be flagged in one run and not in the other.

**Is enough tissue found?** The cells show where there is tissue without depending on the brightness of the stain. anzu closes the gaps between the cell centroids (up to 100 µm) and checks that the tissue found covers at least 90% of that area (`structures.tissue.min_cell_area_covered`). If not, it warns, tries wider closings (`close_um`), and names one that is enough; when none is, the nuclear channel or its stain is the likely cause. The edge of the tissue found is drawn on the first channel map. This check is anzu's own heuristic. It cannot see tissue where no cells were segmented, and it does not warn when too much is taken for tissue.

**Low-signal thresholds for 8-bit and 16-bit images.** A channel is flagged low-signal when its cell signal (the 99th percentile minus the median of the cell means) is a small fraction of the data type's range. One fraction does not fit both bit depths:

- 8-bit images (0 to 255) are usually scaled at export to fill most of their range. The threshold, `qc.channels.low_signal_fraction_8bit`, is 0.4%, about one intensity level. It was set during development on 8-bit PhenoCycler data, where it agreed with which channels the data's owners judged unusable by eye.
- 16-bit images (0 to 65535) are usually written as the camera measured them and use only a small part of the range. A 12-bit camera fills at most 1/16 of it, and background-subtracted images such as Xenium Protein sit close to zero. At 0.4%, every channel of the 10x kidney test set was flagged, DAPI included (DAPI cell signal: 0.32% of the range). The 16-bit threshold, `qc.channels.low_signal_fraction_16bit`, is therefore 0.01%, about 7 intensity levels. On the kidney test set it flags PD-L1, whose brightest cells stand out by fewer than 3 levels, and none of the other channels.

The 16-bit value was chosen on one small public dataset, so it is a starting point rather than a tested limit. Images with a different bit depth use the 16-bit threshold when they are integer and the 8-bit one when they are floating point (their range is taken as the 99.9th percentile of their tissue pixels, so they fill it like an 8-bit export). The threshold used is drawn as the vertical line in the channel score figure, and `tables/qc_channels.csv` gives each channel's signal as a fraction of the range, so a different threshold can be judged without rerunning.

What these flags cannot tell: whether a channel carries information about cell identity. A bright structural channel (for example a membrane or basement-membrane marker) can pass every check and still vary mostly by tissue region, while a dim cell-type marker can be flagged low-signal yet agree well with its own gene (section 9). Channel selection is therefore left to the user (`channels.exclude`), informed by the QC table and by the RNA and protein agreement.

## 4. Cell filters

Cells that fail a filter are left out of every later step (agreement, normalization, clustering, `anzu.h5mu` and the exports), but stay in the tables: `tables/cells_qc.parquet` lists every cell with its result per filter and a `keep` column, and the protein tables keep every cell. The report shows how many cells each filter removes per section, and where they are.

- RNA: at least 10 gene counts and 3 genes (settings), and optionally a maximum fraction of control probe counts.
- Protein: the cell must have protein pixels and not be zero in every channel (a cell that is zero everywhere lies in the zero-filled area outside the scanned region); the top 1% of total intensity is removed; optionally, the top of the summed per-protein z-score.

## 5. Normalization

### RNA

Default: library-size normalization to a total of 100, `log1p`, then scaling per gene. This is the best-ranked preprocessing in a comparison of Xenium workflows (Marco Salas et al. 2025). Option: divide by cell area (relative to the median area) instead of total counts. In imaging-based data the total count per cell depends on which genes the panel contains, so library-size normalization can shift expression differently per cell type; Atta et al. (2024) showed this in simulations and recommended cell area or volume where possible, and Bhuva et al. (2024) showed that library size can be confounded with biology in spatial data. The report plots counts against area per RNA cluster to help choose.

### Protein

1. Subtract a background per section and channel.
2. Transform with `arcsinh(x / cofactor)`: close to linear for small values, logarithmic for large ones, and defined for zero and negative values after background subtraction. This transform is standard for mass cytometry (Bendall et al. 2011) and suits background-subtracted imaging data (Hickey et al. 2021). The automatic cofactor (from the background spread) is **anzu's own heuristic**; the value used per channel is in `tables/protein_normalization.csv`. `protein.transform: none` skips this step.
3. Z-score per channel within each section. Hickey et al. (2021) compared normalizations for cell type identification in CODEX data and found z-score normalization generally effective against noise, and normalization mattered more than the clustering algorithm.

Per-section z-scoring assumes a similar cell composition across sections.

### Differences between sections (both modalities)

RNA is scaled over all cells together, and protein is z-scored per section; neither removes every difference between sections. Sections from different Xenium runs can differ in RNA (slide, run or tissue processing), and protein staining after the Xenium run can differ between sections in more than overall brightness. For these, Harmony (Korsunsky et al. 2019; through harmonypy) can correct a modality's principal components before clustering: `rna.batch_correction: harmony` and `protein.batch_correction: harmony`, each set on its own, with the harmony extra installed. The corrected components are used for that modality's clusters, UMAP, the anchored refinement, WNN and concatenated PCA; the uncorrected ones are kept in the MuData file (`obsm["X_pca_uncorrected"]` of the modality). MOFA+ starts from the normalized values and is not corrected. Without harmonypy, or with a single section, the modality is clustered without correction and the report says so.

Use it when the UMAPs colored by section show sections apart within what should be the same cell types. Harmony separates differences between sections from differences between cell types only when the former are the smaller: in anzu's tests on synthetic data, a shift between two sections half as large as the differences between groups was removed, but a shift as large as those differences was left in place.

## 6. Clustering each modality

PCA, a k-nearest-neighbor graph on the principal components, Leiden clustering (Traag et al. 2019) and a UMAP (McInnes et al. 2018) embedding, through scanpy (Wolf et al. 2018). Leiden runs through igraph (Csardi and Nepusz 2006) for every graph, so all clusterings use the same algorithm.

**Stability of the clusters.** Leiden visits the cells in a random order. When the cells form clear groups, every order finds them; when they do not, each random seed divides the cells differently, and the clusters of a single run look more certain than they are. anzu therefore repeats Leiden on the same graph with other seeds (`integration.stability.n_repeats`, 5 by default) and reports, for every clustering made from a graph:

- the mean ARI between the clusters and the repeats, with a warning below `integration.stability.min_ari` (0.75). The limit is **anzu's own** choice: in tests on synthetic data, cells without any groups gave 0.1 to 0.77 (the highest values in two dimensions), and clearly separate groups 0.85 to 1;
- per cluster, its overlap (Jaccard index) with the most similar cluster of each repeat, following the cluster-wise stability of Hennig (2007). Clusters with a mean overlap below `integration.stability.min_overlap` (0.75, the value from which Hennig calls a cluster stable) are listed.

The clusters themselves do not change. The neighbor graph is not built again, because that takes much longer than Leiden and adds little to the differences between seeds. The refined joint clusters have no graph: they are as stable as the clusters of their anchor, and each split is tested as described in section 7.2. Three things to keep in mind:

- When a clustering is unstable, do not draw conclusions from its single clusters, for example from their density near structures. Use another clustering that is stable, or the channels themselves. A few dim protein channels often give such a clustering. A lower resolution does not always help, so check the values again after changing it.
- Stable clusters are not necessarily cell types: clusters that follow tile seams or sections can be stable, too.
- The test covers the random seed only. It says nothing about how the clusters would change with other cells, channels, settings or software versions.

## 7. Joint clustering

### Why one modality can take over

Joint methods have to decide how much each modality counts. With same-section data the two modalities are rarely of similar quality or dimensionality: sparse counts from a few hundred genes on one side, a few smooth, continuous intensities on the other. Methods that weigh a modality by how well it describes a cell's neighborhood then favor the smooth, low-dimensional modality almost everywhere, whether or not it is the more reliable one, and any technical structure in it (tile seams, regional staining gradients) ends up in the joint clusters. anzu's default is chosen so that this cannot happen silently, and the report contains the checks to see whether it did (section 7.4).

### 7.1 The methods

Heumos et al. (2023) review integration methods across single-cell modalities more broadly. The methods anzu offers:

| Method (`integration.joint`) | Designed for | How modalities are weighted | Use in anzu when | Avoid when |
|---|---|---|---|---|
| **Anchored refinement** (`refine`, default) | Two modalities of unequal reliability or dimensionality | One modality (the anchor) defines the clusters; the other may only split them, and only when the split is stable and seen in several sections | One modality is noisier, dimmer or lower-dimensional, or you are not sure | Both modalities are reliable and you expect cell states that only their combination separates |
| ... `refine.mode: clusters` | Refining modality with enough features for its own principal components | Leiden on the refining modality within each anchor cluster | Protein with tens of good channels, or RNA as the refining modality | The refining channels are few and dim |
| ... `refine.mode: markers` | Dim or noisy protein channels | Per-section high and low calls per channel against a negative reference (or, optionally, a mixture model), then a split by the most balanced marker | Dim 8-bit channels; results read as "cluster 3, CD68hi" | The channel's target is present in every anchor cluster (no negative reference exists; give a control channel) |
| **Concatenated PCA** (`concat_pca`; always computed as the baseline) | Several tables measured on the same observations (multiple factor analysis, MFA; Escofier and Pagès 1994, Abdi et al. 2013) | Each block divided by the standard deviation of its first component, then an explicit `concat.protein_weight` | Both modalities are reasonable; you want one transparent, tunable weight | One modality's structure is mostly technical |
| **Weighted nearest neighbors** (`wnn`, optional) | CITE-seq: RNA and a panel of antibody-derived tags from the same droplet, both counts of similar quality (Stoeckius et al. 2017; Hao et al. 2021) | A weight per cell from how well each modality predicts the cell's neighbors | Both modalities are reliable and of comparable dimensionality | One modality is low-dimensional and smooth (it then dominates), or many cells are identical in one modality (weights become undefined; anzu stops with a message) |
| **MOFA+** (`mofa`, optional extra) | Multi-omics factor analysis: factors shared by several modalities and factors specific to one (Argelaguet et al. 2020) | Learned per factor and modality, with a likelihood per modality | You want shared and modality-specific axes of variation rather than one clustering | You need a quick default; it is slower and needs choices (number of factors) |

WNN runs through muon (Bredikhin et al. 2022). As in Seurat, the principal components are scaled to unit length per cell before the per-modality neighbor search that WNN starts from.

### 7.2 Anchored refinement in detail

This is the sub-clustering step that single-cell analyses routinely use (cluster, then cluster again within one cluster; for example the `restrict_to` option of scanpy's Leiden), with the second step done on the other modality and guarded by three checks.

1. Cluster the anchor modality as in section 6.
2. Within each anchor cluster, find groups in the refining modality (`clusters` or `markers` mode, below). Groups smaller than `refine.min_cells` cells or `refine.min_fraction` of the cluster are merged into the nearest larger group.
3. Accept a split only if
   - **it is stable**: clustering random subsamples (`refine.subsample`, `refine.n_repeats`) of the anchor cluster gives the same split, with a mean adjusted Rand index (ARI) of at least `refine.min_stability`. Judging clusters by whether they survive perturbation of the data follows Ben-Hur et al. (2002);
   - **it is seen in several sections**: every subcluster holds at least `refine.min_sample_share` of the anchor cluster's cells in at least `refine.min_samples` sections. A split that exists in one section only is often technical (staining, a seam, a fold).

#### Marker calls in `markers` mode

`markers` mode calls each feature high or low in each cell, then splits an anchor cluster by the marker whose high and low groups are most balanced, if between `refine.min_positive` (10%) and 90% of the cluster's cells are high in every section that holds at least `refine.min_cells` of the cluster's cells, and there are at least `refine.min_samples` such sections. Genes are high from `refine.rna_min_count` counts. For protein channels there are two ways to call a cell (`refine.gating`).

**Why not wait for two peaks.** Cytometry gating often looks for a dip between a negative and a positive peak. Per-cell intensities in tissue images rarely show one, for several reasons:

- Some targets have no negative population (extracellular matrix, membrane proteins on every cell, broadly expressed intermediate filaments).
- A rare or dimly expressed target barely changes the histogram.
- Signal from neighboring cells spills over segmentation boundaries, so negative cells pick up some signal (Bai et al. 2021).
- Autofluorescence adds a broad, cell-associated background; in human brain, lipofuscin is a known source (Schnell et al. 1999).
- In dim 8-bit images most pixels are 0, so a channel's distribution is a spike at zero with a tail.

GammaGateR's authors describe the same problem for multiplexed immunofluorescence: noise and artifacts make marker histograms look continuous or unimodal (Xiong et al. 2024).

**`gating: reference` (default): brighter than a negative reference.** In each section, a cell is high when its cell mean is above the 99th percentile (`refine.reference_quantile`) of a negative reference in that section. Ties at the threshold, common in 8-bit data, count as low. The idea is the limit of blank of clinical chemistry, a high quantile of measurements of blank samples (Armbruster and Pry 2008), and the determination of positivity against controls in flow cytometry (Maecker and Trotter 2006). It needs no second peak. It fixes the share of reference cells called high (about 1%), so the result has a plain meaning: "brighter than 99% of cells that should be negative". When a channel carries no signal above its reference, no cluster has more than a few percent high cells, and nothing is split. The reference is one of two things:

- **The anchor clusters with the lowest signal (default).** For each channel and section, the anchor clusters are ordered by their mean, and the lowest are taken until they hold `refine.reference_share` (20%) of the section's cells. Using cells that should be negative as the background follows RESTORE, which takes cells positive for a mutually exclusive marker as the background for another (Chang et al. 2020). This needs no cell type labels: the anchor clusters are anzu's own. Means rather than medians order the clusters, because in dim 8-bit channels most cell medians are 0.
- **A control channel (`refine.controls`, for example `{CD45: CD20}`).** A channel imaged with the same dye whose target is (nearly) absent from the tissue measures that dye's background and autofluorescence in every cell. It does not measure the other antibody's own nonspecific binding, and it is compared on raw intensities, so different exposure times of the two antibodies shift the threshold. The control may be a channel excluded from clustering. Where the control was not measured in a section, the cluster reference is used, and the table says so.

Things to keep in mind:

- The calls mean "high" and "low", not proof of two populations, so subclusters are named "CD68hi" and "CD68lo".
- With the cluster reference, the reference clusters themselves have about 1% high cells by construction and are never split by that channel.
- When a target is present in every cluster, the reference contains positive cells, the threshold rises and fewer cells are called high. The error goes toward fewer splits. A control channel avoids it.
- `refine.min_positive` (10%) should stay well above the reference's own rate of high calls (1%).
- Calls are made per section, so a seam or gradient that crosses the threshold is not removed; the spatial check below flags subclusters that follow it.
- Whole-cell means of extracellular targets (for example fibronectin or laminin in the matrix around vessels) pick up the matrix next to a cell, so a split by such a channel may describe a cell's surroundings rather than the cell. `refine.exclude_markers` keeps chosen features from splitting clusters; they are still used for clustering and still appear in the gating table.

The report lists, per channel and section, the reference used, the threshold, the share of high cells and the anchor cluster with the most high cells, so a channel without signal is visible as such. When no marker splits a cluster, the refinement table names the marker that came closest and its minority share (the smaller of the high and low shares) in its least balanced section. Using the lowest clusters as the reference and the 20% share are **anzu's own** choices.

**`gating: mixture`: two peaks.** A two-component Gaussian mixture per section and channel, used only where the two components are clearly apart: Ashman's D at least `refine.min_separation` (default 2; Ashman et al. 1994). This mirrors gating in cytometry and suits bright channels with clear positive and negative populations. In dim channels it calls almost nothing, because few channels reach that separation. Subclusters are named "CD68+" and "CD68-".

**An alternative outside anzu: GammaGateR.** GammaGateR (Xiong et al. 2024; R, GPL-3) fits a zero-inflated two-component gamma mixture per channel and slide and returns each cell's probability of being positive. It works on unimodal-looking histograms through user-set bounds on where each component's peak may lie, chosen per marker from overlaid histograms and checked in diagnostic plots. It suits users who want soft per-cell probabilities and are willing to set and check these bounds per marker. It does not test whether a channel has signal above background: a two-component mixture always returns a positive component. Its evaluation used Cell DIVE and Vectra data. anzu does not call it; the per-cell protein values in `anzu.h5mu` can be used as its input.

The refinement table in the report lists, per anchor cluster, whether it was split, the stability, the marker (markers mode), the features that separate the subclusters, and otherwise why it was not split.

**Spatial check: suspected tiling artifacts (a flag, not a filter).** Tile seams and regional staining differences recur in every section, so a split that follows them passes the section check above. After refinement, anzu compares each subcluster with its anchor cluster on a grid of square blocks (`refine.block_um`, default 500 µm) in each section. The measure is the total variation distance between the two block distributions (half the sum over blocks of the absolute difference between the fractions of the subcluster and of the whole cluster in that block). Small groups look concentrated by chance, so the mean distance of random groups of the same size (20 permutations) is subtracted, and the result is scaled to run from 0 (spread like its cluster) to 1 (in entirely different blocks). The median over the sections where the subcluster appears is compared with `refine.flag_concentration` (default 0.4). From that value on, a subcluster is flagged as a **suspected tiling artifact**: it occupies other blocks of tissue than its own cluster, which is what tile seams and regional staining differences produce. Flagged subclusters are kept, listed with a warning, and drawn on a map next to the rest of their cluster, together with their driving channels that channel QC flagged as tiled. Two things to keep in mind:

- A high value does not prove an artifact. A real cell state can be regional (for example a cell type in white matter and in gray matter); rectangular blocks that follow the acquisition tiles point to an artifact, smooth anatomical regions may not.
- When a cluster is split in two halves by region, both halves are equally concentrated, because each is the other's complement.

This check is anzu's own heuristic. Spatial autocorrelation statistics such as Moran's I answer a different question (are cells of a group near each other?), which real cell types also satisfy; the check here asks whether a subcluster occupies other parts of the tissue than its own cluster.

### 7.3 Which modality is the anchor

`refine.anchor: auto` takes the modality with more features after exclusions (RNA on a tie). More features usually means more information to define cell types, but it does not mean more reliable measurements: a 40-channel protein panel of high quality may be a better anchor than a 100-gene panel. Set `refine.anchor` explicitly when you know which modality is more reliable, and compare both in the report.

### 7.4 Checks in the report

- **Agreement of the joint clustering with each modality** (ARI and normalized mutual information, NMI). A joint clustering that barely agrees with one modality is driven by the other.
- **Spatial maps** of every clustering. Straight edges, stripes at regular spacing or rectangular patches point to tile seams or staining artifacts.
- **Subcluster maps and the spatial check** of anchored refinement (section 7.2): subclusters that sit in other blocks of tissue than the rest of their cluster are flagged as a suspected tiling artifact.
- **Stability of the clusters** under other random seeds, per clustering and per cluster (section 6).
- **WNN modality weights** per cluster and per external label, and a warning when one modality's median weight is below 0.4 in clusters holding nearly all cells.
- **Dependence on section**: UMAPs colored by section.

## 8. Comparing clusterings

ARI (Hubert and Arabie 1985) and NMI between every pair of clusterings and external labels, contingency heatmaps, and a table of what the joint clustering adds over each single modality.

## 9. RNA and protein agreement for shared markers

For a gene and protein that should agree (for example CD68 transcript and CD68 protein), anzu compares them with rank-based statistics, because per-cell correlation is low by construction for sparse counts: the protein percentile within the section by transcript count (0, 1, 2, 3 or more), Spearman correlation, and the overlap between the top RNA and top protein cells (equal numbers of each) against the overlap expected by chance (fold enrichment), with a bootstrap percentile interval (Efron and Tibshirani 1993). Tied protein values at the cutoff, common in 8-bit images, count fractionally. The construction of this comparison is anzu's own, assembled from these standard statistics.

## 10. Limitations

- Results depend on upstream segmentation and registration; anzu measures registration quality but cannot fix it.
- Cell outlines from a file are checked for their position on the image, not for their quality: missed, merged or split cells are not detected.
- Protein intensities depend on how large the cells are drawn, so cells from different segmentations (for example Xenium's in one section and QuPath's in another) are not fully comparable.
- Whole-cell means mix compartments and pick up signal from neighbors in dense tissue.
- 8-bit images limit dynamic range; anzu reports it but cannot recover the lost information.
- The low-signal threshold for 16-bit images was set on one small public dataset (section 3).
- Xenium Protein pixels that 10x set to 0 are left out at full resolution. The low-resolution level used for the channel background is made by 10x from the full-resolution image, so there those pixels may already be averaged with their neighbors; they are a few percent of the tissue, so the background changes little.
- Tile seams are detected and shown, not corrected. Neither anchored refinement nor marker calls remove a seam that crosses a cluster or a gate; the spatial check flags subclusters that follow blocks of tissue, but cannot tell a tile artifact from a regional cell state, so the maps remain the check.
- Per-section z-scoring assumes similar cell composition across sections.
- The default thresholds of the refinement checks are settings, not validated optima; the refinement table shows their effect.
- Reference-based marker calls fix the false-positive rate against the reference, not the sensitivity: dim positive cells below the threshold are called low.

## References

- Abdi H, Williams LJ, Valentin D. Multiple factor analysis: principal component analysis for multitable and multiblock data sets. WIREs Computational Statistics 5, 149–179 (2013). https://doi.org/10.1002/wics.1246
- Argelaguet R, Arnol D, Bredikhin D, et al. MOFA+: a statistical framework for comprehensive integration of multi-modal single-cell data. Genome Biology 21, 111 (2020). https://doi.org/10.1186/s13059-020-02015-1
- Armbruster DA, Pry T. Limit of blank, limit of detection and limit of quantitation. The Clinical Biochemist Reviews 29 (Suppl 1), S49–S52 (2008). https://pmc.ncbi.nlm.nih.gov/articles/PMC2556583/
- Ashman KM, Bird CM, Zepf SE. Detecting bimodality in astronomical datasets. The Astronomical Journal 108, 2348–2361 (1994). https://doi.org/10.1086/117248
- Atta L, Clifton K, Anant M, Aihara G, Fan J. Gene count normalization in single-cell imaging-based spatially resolved transcriptomics. Genome Biology 25, 153 (2024). https://doi.org/10.1186/s13059-024-03303-w
- Bai Y, Zhu B, Rovira-Clavé X, et al. Adjacent cell marker lateral spillover compensation and reinforcement for multiplexed images. Frontiers in Immunology 12, 652631 (2021). https://doi.org/10.3389/fimmu.2021.652631
- Ben-Hur A, Elisseeff A, Guyon I. A stability based method for discovering structure in clustered data. Pacific Symposium on Biocomputing 7, 6–17 (2002). https://doi.org/10.1142/9789812799623_0002
- Bendall SC, Simonds EF, Qiu P, et al. Single-cell mass cytometry of differential immune and drug responses across a human hematopoietic continuum. Science 332, 687–696 (2011). https://doi.org/10.1126/science.1198704
- Bhuva DD, et al. Library size confounds biology in spatial transcriptomics data. Genome Biology 25, 99 (2024). https://doi.org/10.1186/s13059-024-03241-7
- Bredikhin D, Kats I, Stegle O. MUON: multimodal omics analysis framework. Genome Biology 23, 42 (2022). https://doi.org/10.1186/s13059-021-02577-8
- Chang YH, Chin K, Thibault G, Eng J, Burlingame E, Gray JW. RESTORE: Robust intEnSiTy nORmalization mEthod for multiplexed imaging. Communications Biology 3, 111 (2020). https://doi.org/10.1038/s42003-020-0828-1
- Csardi G, Nepusz T. The igraph software package for complex network research. InterJournal Complex Systems 1695 (2006).
- Efron B, Tibshirani RJ. An Introduction to the Bootstrap. Chapman & Hall/CRC (1993).
- Escofier B, Pagès J. Multiple factor analysis (AFMULT package). Computational Statistics & Data Analysis 18, 121–140 (1994). https://doi.org/10.1016/0167-9473(94)90135-X
- Goltsev Y, Samusik N, Kennedy-Darling J, et al. Deep profiling of mouse splenic architecture with CODEX multiplexed imaging. Cell 174, 968–981 (2018). https://doi.org/10.1016/j.cell.2018.07.010
- Hao Y, Hao S, Andersen-Nissen E, et al. Integrated analysis of multimodal single-cell data. Cell 184, 3573–3587 (2021). https://doi.org/10.1016/j.cell.2021.04.048
- Hennig C. Cluster-wise assessment of cluster stability. Computational Statistics & Data Analysis 52, 258–271 (2007). https://doi.org/10.1016/j.csda.2006.11.025
- Heumos L, Schaar AC, Lance C, et al. Best practices for single-cell analysis across modalities. Nature Reviews Genetics 24, 550–572 (2023). https://doi.org/10.1038/s41576-023-00586-w
- Hickey JW, Tan Y, Nolan GP, Goltsev Y. Strategies for accurate cell type identification in CODEX multiplexed imaging data. Frontiers in Immunology 12, 727626 (2021). https://doi.org/10.3389/fimmu.2021.727626
- Hubert L, Arabie P. Comparing partitions. Journal of Classification 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
- 10x Genomics. Xenium Onboard Analysis: protein algorithms overview. https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/algorithms-overview/protein-algorithms (checked 30/11/2026)
- Janesick A, Shelansky R, Gottscho AD, et al. High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. Nature Communications 14, 8353 (2023). https://doi.org/10.1038/s41467-023-43458-x
- Korsunsky I, Millard N, Fan J, et al. Fast, sensitive and accurate integration of single-cell data with Harmony. Nature Methods 16, 1289–1296 (2019). https://doi.org/10.1038/s41592-019-0619-0
- Maecker HT, Trotter J. Flow cytometry controls, instrument setup, and the determination of positivity. Cytometry Part A 69A, 1037–1042 (2006). https://doi.org/10.1002/cyto.a.20333
- Marco Salas S, et al. Optimizing Xenium In Situ data utility by quality assessment and best-practice analysis workflows. Nature Methods 22, 813–823 (2025). https://doi.org/10.1038/s41592-025-02617-2
- Marconato L, Palla G, Yamauchi KA, et al. SpatialData: an open and universal data framework for spatial omics. Nature Methods 22, 58–62 (2025). https://doi.org/10.1038/s41592-024-02212-x
- McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for dimension reduction. arXiv 1802.03426 (2018). https://arxiv.org/abs/1802.03426
- Schnell SA, Staines WA, Wessendorf MW. Reduction of lipofuscin-like autofluorescence in fluorescently labeled tissue. Journal of Histochemistry & Cytochemistry 47, 719–730 (1999). https://doi.org/10.1177/002215549904700601
- Stoeckius M, Hafemeister C, Stephenson W, et al. Simultaneous epitope and transcriptome measurement in single cells. Nature Methods 14, 865–868 (2017). https://doi.org/10.1038/nmeth.4380
- Traag VA, Waltman L, van Eck NJ. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
- Wolf FA, Angerer P, Theis FJ. SCANPY: large-scale single-cell gene expression data analysis. Genome Biology 19, 15 (2018). https://doi.org/10.1186/s13059-017-1382-0
- Xiong J, Kaur H, Heiser CN, et al. GammaGateR: semi-automated marker gating for single-cell multiplexed imaging. Bioinformatics 40, btae356 (2024). https://doi.org/10.1093/bioinformatics/btae356
