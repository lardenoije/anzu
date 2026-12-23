# Proximity to structures

The proximity step describes how cell types and transcripts are spread around the structures of a sample, such as amyloid plaques. It runs after the structures step (and after `integrate`, for the clusters) as part of `anzu run`, or on its own:

```bash
anzu proximity anzu.yaml
```

This page covers the first part of the proximity analyses: densities by distance. Models of each gene and protein against distance, with tests that respect the variation between donors and between structures, follow in a later version.

## What is counted

For each structure name, anzu counts by distance to the nearest structure:

- the cells of each cluster, for every clustering in `anzu.h5mu` (RNA, protein and the joint clusterings), placed by their centroid;
- the transcripts of each gene, from Xenium's `transcripts.parquet`, placed by their own position.

Each count is divided by the tissue area at that distance, which gives a density (cells or transcripts per mm² of tissue). The tissue, cells and transcripts that count are the same as in the structures step: the stained region only, without what lies closer to unstained tissue or a censoring object than to any structure (see [Structures and curation](structures.md)). Transcripts with a quality value below `min_qv` (20, as in Xenium's count matrix) are left out.

### Distance is continuous

The counts and the area are smoothed with the same Gaussian kernel (sigma `kde_bandwidth_um` of the structure's settings, 5 µm by default), and the density at each distance is their ratio. No distance bands have to be chosen. A curve is left out where the tissue under the kernel would hold fewer than `min_expected` cells or transcripts of that cluster or gene (50 by default): there, the estimate would mostly be noise. The value "at the edge" is the curve at the structure's outline; with the kernel it reflects roughly the first 10 µm.

### Transcripts without segmentation

Transcripts are counted where they are, whichever cell they were assigned to, and also when they were assigned to none. Cell segmentation therefore plays no part in the gene curves: a transcript that a segmentation assigns to the wrong cell is still counted at the right distance. Astronomers measure faint signals around many objects in the same way (stacking). The other side is that a gene curve mixes all cell types: a gene that rises next to plaques may do so because the cells that express it gather there. The cluster curves show whether that happens.

## The two measures

Both are relative, so clusters and genes of very different abundance can be compared on one scale. 1 means "the same as over the whole region".

| Measure | Meaning | Example |
|---|---|---|
| Relative density | The density at a distance divided by the density over the whole region. | Microglia at 3: three times as many microglia per mm² next to plaques as on average. |
| Relative share | The relative density divided by that of all cells (clusters) or all transcripts (genes): the share of the cells or transcripts, relative to the share over the region. | A gene at 2: next to plaques it makes up twice its usual share of all transcripts. |

The two differ when the overall density changes with distance. If there are fewer cells next to plaques, every cluster's relative density falls there; only a cluster whose share rises is gathering there. The cluster figure shows both: each cluster's relative density, and that of all cells as a dashed gray line. Where a cluster's line runs above the gray line, its share is raised.

## Samples and donors

Profiles are computed per sample. Sections from the same donor (or animal) are added up first: set `donor` on each sample.

```yaml
samples:
  - id: mouse1_a
    donor: mouse1
    # ...
  - id: mouse1_b
    donor: mouse1
    # ...
```

Without `donor`, each sample is its own donor. Adding the counts and areas of a donor's sections is the same as treating them as one large section. The donors are then combined by averaging their log curves, so every donor has the same weight whatever the size of its sections. The line for all donors keeps the same donors along its whole length: those with a value at the structures' edge, or, when there is no average at the edge, at the first distance that has one (at least half of all donors need a value there, and [fewer than half may be zero](#donors-without-cells-near-the-structures)). Otherwise it would jump wherever a donor's curve starts or ends, which looks like an effect of distance. A donor whose curve only starts further away still has its own line. The summary table gives, per cluster and gene, the range between donors and how many donors are above or below 1 at the edge.

### Donors without cells near the structures

A donor can have no cells of a cluster (or no transcripts of a gene) near the structures for three different reasons. The summary table keeps them apart, at two places: inside the structures, and at their edge (the first value of the curve). "Cells" below also means the transcripts of a gene.

| Status | Meaning | Counted in |
|---|---|---|
| Too little tissue | Fewer than `min_expected` cells of the cluster would be expected there. The donor says nothing about this place. | Not counted |
| Zero | There is enough tissue, but it holds no cells of the cluster. This is a result, not missing data: a sign of depletion, unless the place holds no cells of any cluster, which can also be technical. At the edge, it means no cells within reach of the kernel (four times `kde_bandwidth_um`, 20 µm by default). | `n_zero_inside`, `n_zero_edge`; at the edge also `n_lower` |
| Absent | The donor has no cells of the cluster anywhere in its region, or the gene was not measured. Nothing can be said about distance. | `n_absent` only |

The log2 of 0 does not exist, so a zero donor has no log2 value (NaN), just like a donor with too little tissue. anzu does not add a small number (a pseudocount) to get around this, because the result would then depend on that number. Instead:

- The log2 averages over donors use only the donors with cells there. They are therefore higher than they would be with the zero donors, whether the other donors are raised or lowered.
- When half or more of the donors with enough tissue at a place are zero, the averages there are NaN. An average of the few other donors could show a cluster as raised while most donors have none of it there. This holds inside the structures and at every distance, in the summary table, the curves table and the figures. The line for all donors then starts, or continues, further out. The dashed line for all cells follows the same rule. A line that starts further out averages the donors that have a value where it starts, including those that were zero only closer to the structures; its first values are often very low. A donor that is still zero there is left out of the whole line.
- `n_lower` includes the zero donors. The exception is a donor without cells of any cluster at the edge: it has no share to compare, so it counts only in `n_zero_edge`.

So NaN does not always mean too little tissue. The column `note` says in words why a value is NaN, and which donors are zero or absent (by name for up to five donors, otherwise only how many). For example, with three donors of which two have no microglia near plaques, `log2_share_inside` and `log2_share_edge` are NaN, `n_units` is 3, `n_higher` 1, `n_lower` 2 and `n_zero_edge` 2: lower in two of three donors. The note in that row is:

> Inside: zero cells of this cluster in 2 of 3 donors with enough tissue (D2, D3); that is half or more, so averages are NaN. Edge: zero cells of this cluster in 2 of 3 donors with enough tissue (D2, D3); that is half or more, so averages are NaN.

With one zero donor of three, and a fourth donor without any of these cells, the averages have a value and the note is:

> Inside: zero cells of this cluster in 1 of 3 donors with enough tissue (D3); averages use only the other 2 and are higher than with all 3. Edge: zero cells of this cluster in 1 of 3 donors with enough tissue (D3); averages use only the other 2 and are higher than with all 3. No cells of this cluster anywhere: 1 of 4 donors (D4).

When a donor is zero for any cluster or gene, the step also says so in its output and in the report's findings.

The figures show each donor as a thin line and all donors together as a thick line, so the agreement between donors is visible. A donor that is zero at a place has no line or diamond there. Where there is no average, the thick line is missing and the heatmap is hatched, which is not the same as the gray of "no difference". These are descriptions, not tests: with a few donors, a difference can be large in one donor and absent in another. The next part of the proximity analyses adds the tests.

## Settings

```yaml
proximity:
  clusterings: null      # default: every clustering in anzu.h5mu; or for example [rna, joint]
  transcripts: true      # count transcripts from transcripts.parquet
  min_qv: 20
  min_expected: 50
  figure_max_um: 200     # largest distance in the figures
  top_genes: 12          # genes shown per direction
```

The kernel width and the farthest distance in the tables (the last edge of `density_bands_um`, 500 µm by default) come from the structure's own settings, so the proximity curves match the cell density of the structures section.

## Outputs

| File | Content |
|---|---|
| `tables/proximity_curves.parquet` | The curves, every 2 µm from 0 to the last edge of `density_bands_um`: `structure`, `group` (the clustering, for example `rna:leiden`, or `transcripts`), `level` (`sample`, `donor` or `all donors`), `unit` (the sample or donor ID, `all` for all donors), `feature` (the cluster or gene), `distance_um`, `relative_density`, `relative_share` and `n_units` (donors behind the value). In the rows of a sample or donor, NaN means too little tissue, a feature that the donor does not have at all or, for the share, no cells or transcripts of any kind there; 0 means enough tissue without any cells or transcripts of the feature. Sample rows are written only when some donor has several sections. For all donors, the ratios are geometric means over the donors with a value above 0, so `n_units` here does not count zero donors, unlike in the summary. They are NaN, with `n_units` 0, where half or more of the donors with enough tissue are zero, and where too few donors, or not all donors of the line, have a value. |
| `tables/proximity_summary.csv` | One row per feature and unit: `count`, `density_per_mm2`, and the log2 relative density and share at the edge and inside the structures (`log2_density_edge`, `log2_share_edge`, `log2_density_inside`, `log2_share_inside`). For all donors also the range of `log2_share_edge` between the donors with a value (`log2_share_edge_min`, `log2_share_edge_max`). The columns with counts and the note are explained below. |
| `figures/proximity_<name>_clusters_<clustering>.png` | Each cluster's relative density by distance, per donor and for all donors. The titles give the cells counted: cells outside the stained region and censored cells are not. |
| `figures/proximity_<name>_genes_heatmap.png` | The genes most raised and most lowered at the edge (relative share), by distance and inside the structures. Hatched where there is no average over donors. |
| `figures/proximity_<name>_genes.png` | The same genes per donor. |

### Counts of donors in the summary

| Column | Donors counted |
|---|---|
| `n_units` | With enough tissue at the edge, including zero donors. |
| `n_higher`, `n_lower` | With a share at the edge above 1 and below 1. Zero donors count as lower, unless they have no cells of any cluster there. |
| `n_zero_edge` | With enough tissue at the edge but no cells there. |
| `n_units_inside` | With enough tissue inside the structures, including zero donors. |
| `n_zero_inside` | With enough tissue inside the structures but no cells there. |
| `n_absent` | Without any cells in the whole region, or without the gene in their panel. |
| `note` | Not a count: an explanation of zeros, absent donors and NaN values in words. Empty when there is nothing to explain. |

The rows of a donor or sample have the same columns, with 0 or 1 for the donor or sample itself. A gene that was not measured in a donor has no row for that donor. The reasons for NaN in the averages for all donors are:

- No donor has enough tissue there (`n_units_inside` or `n_units` is 0): every donor has too little tissue or is absent.
- Half or more of the donors with enough tissue are zero.
- At the edge only: fewer than half of all donors have a value above 0 there (see [Samples and donors](#samples-and-donors)).

### Reading the curves in R

```r
library(arrow)
curves <- read_parquet("anzu_output/tables/proximity_curves.parquet")
gfap <- subset(curves, group == "transcripts" & feature == "GFAP" & level == "donor")
library(ggplot2)
ggplot(gfap, aes(distance_um, relative_share, color = unit)) +
  geom_line() + scale_y_log10() + geom_hline(yintercept = 1, linetype = "dashed") +
  labs(x = "distance to the nearest plaque (µm)", y = "share of transcripts, relative to the region")
```

## Limitations

- A donor with few structures has little tissue close to them, so it has curves only further away, or none, and adds nothing to the result at the edge. Check `n_units` before calling a result one of all donors.
- A donor with only one or a few cells near the edge is not zero, but gets a very low value that can dominate the average of all donors. A donor with none there is left out of that average instead, so one cell more or less can change it a lot. Look at `n_higher`, `n_lower` and the rows of the donors as well, not only at the average.
- The figures and curves for all donors average only the donors with a value above 0. Where fewer than half of the donors with enough tissue are zero, there can still be an average, and it does not show that some donors are zero. The genes in the figures are picked by `log2_share_edge`, so a gene without transcripts at the edge in half or more of the donors with enough tissue is never among the most lowered, although its depletion may be the strongest. Look for these genes in the summary table, with `n_zero_edge` above 0.
- Distance to the nearest structure also changes with the region of the tissue: far from plaques may mean another brain region, such as white matter. A cluster or gene that differs between regions can then look as if it changes with distance. The curves near the structures (the first 50 to 100 µm) are less affected than those far away. Adjusting for region is part of the next part of the analysis.
- Transcripts are counted only for Xenium samples with `transcripts.parquet`. Other samples take part in the cluster curves only.
- Cells are placed by their centroid and transcripts by their position, both on the structure's distance map (pixels of about 0.85 µm), so distances are accurate to about half a micrometer.
