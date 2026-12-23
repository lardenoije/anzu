# anzu_to_seurat.R: build a Seurat object from an anzu export (for Seurat 5 and 6, which
# share the object classes of SeuratObject 5; tested with Seurat 5.5.0 and 6.0.1).
#
# Usage (anzu export --to seurat runs this for you when R is installed):
#   Rscript anzu_to_seurat.R <export folder> <output .rds>
#
# The export folder (output_dir/export/seurat) holds files written by anzu:
#   rna.h5ad      RNA (only when a sample has transcriptomics): normalized values (X), raw counts (layers/counts), the cell table,
#                 PCA, UMAP and neighbor graphs, and the embeddings of both modalities
#                 together (for example the WNN UMAP)
#   protein.h5ad  protein (only when a sample has a protein image): normalized values (X),
#                 raw means (layers/raw: each channel in the compartment it was normalized
#                 from), raw means per compartment (layers/mean_cell, mean_nucleus,
#                 mean_cytoplasm), PCA, UMAP and graphs
#   outlines.h5   cell and nucleus outlines as vertex tables (µm)
#
# The object has:
#   - assays "RNA" (layers counts and data) and "protein" (layers counts = raw means,
#     data = normalized values, and mean_cell, mean_nucleus, mean_cytoplasm). An assay that
#     no sample has is absent. When only some samples have a modality, its assay and
#     reductions hold the cells of those samples only (Seurat 5 allows assays with fewer
#     cells), and in its graphs the other cells have no neighbors;
#   - cell names = anzu cell keys ("<sample_id>:<cell_id>");
#   - metadata: the cell table with every clustering (rna_leiden, protein_leiden,
#     leiden_refined, joint_cluster, ...) as factors; Idents() is joint_cluster, or in a
#     run without a joint clustering rna_leiden, or protein_leiden without RNA;
#   - reductions pca and umap (RNA), protein_pca and protein_umap, and the joint ones;
#   - graphs RNA_connectivities, RNA_distances, protein_connectivities, ...;
#   - one field of view (FOV) per sample, named fov_<sample>, with centroids, cell outlines
#     ("segmentation") and nucleus outlines ("nucleus"), so ImageDimPlot works.
#
# Coordinates are in µm in the reference frame: the Xenium output's, or the protein image's
# for samples without transcriptomics (origin top-left, x right, y down). Nothing is recomputed here: the values are the ones anzu computed.
# Seurat 6 plots fields of view with y down, matching anzu's report; Seurat 5 plots the same
# coordinates with y up, so its plots are upside down.
#
# Needs: Seurat (5 or 6), SeuratObject (>= 5.0), anndataR (Bioconductor), rhdf5 (Bioconductor),
# Matrix.

suppressPackageStartupMessages({
  library(Matrix)
  library(SeuratObject)
  library(Seurat)
  library(anndataR)
  library(rhdf5)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("usage: Rscript anzu_to_seurat.R <export folder> <output .rds>", call. = FALSE)
}
export_dir <- args[[1]]
output_rds <- args[[2]]

# Features x cells, column-compressed (the layout Seurat uses). AnnData stores cells x
# features, so every matrix is transposed.
features_by_cells <- function(m, features, cells) {
  m <- as(t(as(m, "CsparseMatrix")), "CsparseMatrix")
  dimnames(m) <- list(features, cells)
  m
}

# A reduction from an embedding matrix (cells x dimensions). Rows of NaN belong to cells
# outside the method (a joint embedding when some samples have only RNA) and are left out.
reduction <- function(embedding, cells, key, assay) {
  embedding <- as.matrix(embedding)
  rownames(embedding) <- cells
  embedding <- embedding[stats::complete.cases(embedding), , drop = FALSE]
  colnames(embedding) <- paste0(key, seq_len(ncol(embedding)))
  CreateDimReducObject(embeddings = embedding, key = key, assay = assay)
}

# Progress messages with the time since the start, so slow parts are visible.
started <- Sys.time()
progress <- function(...) {
  message(sprintf("[%6.1f s] ", as.numeric(difftime(Sys.time(), started, units = "secs"))), ...)
}

progress("Reading ", export_dir)
# Each modality's table, or NULL when no sample has the modality.
read_table <- function(name) {
  file <- file.path(export_dir, name)
  if (file.exists(file)) read_h5ad(file) else NULL
}
rna <- read_table("rna.h5ad")
protein <- read_table("protein.h5ad")
if (is.null(rna) && is.null(protein)) {
  stop("no rna.h5ad or protein.h5ad in ", export_dir, call. = FALSE)
}
rna_cells <- if (is.null(rna)) character(0) else rna$obs_names
protein_cells <- if (is.null(protein)) character(0) else protein$obs_names
# All cells of the object, in the order outlines.h5 refers to: the RNA cells, then the cells
# of samples without transcriptomics.
cells <- union(rna_cells, protein_cells)

progress("Building the assays")
# ---- Assays ------------------------------------------------------------------------------
# Seurat does not allow underscores in feature names and replaces them with dashes (with a
# warning). anzu keeps the original names in the assay's feature metadata.
assays <- list()
if (!is.null(rna)) {
  assays$RNA <- CreateAssay5Object(
    counts = features_by_cells(rna$layers[["counts"]], rna$var_names, rna_cells),
    data = features_by_cells(rna$X, rna$var_names, rna_cells)
  )
}
if (!is.null(protein)) {
  protein_assay <- CreateAssay5Object(
    counts = features_by_cells(protein$layers[["raw"]], protein$var_names, protein_cells),
    data = features_by_cells(protein$X, protein$var_names, protein_cells)
  )
  for (comp in c("cell", "nucleus", "cytoplasm")) {
    layer <- paste0("mean_", comp)
    if (layer %in% names(protein$layers)) {
      m <- features_by_cells(protein$layers[[layer]], rownames(protein_assay), protein_cells)
      LayerData(protein_assay, layer = layer) <- m
    }
  }
  assays$protein <- protein_assay
}

# The cell table. Both modality tables carry all its columns, each for its own cells.
cell_table <- function(table) {
  if (is.null(table)) return(NULL)
  obs <- as.data.frame(table$obs)
  rownames(obs) <- table$obs_names
  obs
}
meta <- cell_table(rna)
if (is.null(meta)) {
  meta <- cell_table(protein)
} else if (length(cells) > length(rna_cells)) {
  extra <- cell_table(protein)[setdiff(protein_cells, rna_cells), , drop = FALSE]
  meta <- rbind(meta, extra[, colnames(meta), drop = FALSE])
}
main <- names(assays)[[1]]  # "RNA" when there is any
if (length(cells) == ncol(assays[[main]])) {
  obj <- CreateSeuratObject(assays[[main]], assay = main, meta.data = meta, project = "anzu")
  for (name in setdiff(names(assays), main)) obj[[name]] <- assays[[name]]
} else {
  # Some samples have only RNA and others only protein, so no assay has all the cells.
  # CreateSeuratObject() takes the cells from one assay; here the object gets them from the
  # cell table.
  for (name in names(assays)) Key(assays[[name]]) <- paste0(tolower(name), "_")
  obj <- new("Seurat", assays = assays, meta.data = meta, active.assay = main,
             active.ident = factor(stats::setNames(rep("anzu", length(cells)), cells)),
             project.name = "anzu", version = packageVersion("SeuratObject"))
  validObject(obj)
}

progress("Adding reductions and graphs")
# ---- Reductions and graphs ---------------------------------------------------------------
obsm_rna <- if (is.null(rna)) list() else rna$obsm
obsm_protein <- if (is.null(protein)) list() else protein$obsm
if (!is.null(obsm_rna[["X_pca"]])) obj[["pca"]] <- reduction(obsm_rna[["X_pca"]], rna_cells, "PC_", "RNA")
if (!is.null(obsm_rna[["X_umap"]])) obj[["umap"]] <- reduction(obsm_rna[["X_umap"]], rna_cells, "UMAP_", "RNA")
if (!is.null(obsm_protein[["X_pca"]])) {
  obj[["protein_pca"]] <- reduction(obsm_protein[["X_pca"]], protein_cells, "proteinPC_", "protein")
}
if (!is.null(obsm_protein[["X_umap"]])) {
  obj[["protein_umap"]] <- reduction(obsm_protein[["X_umap"]], protein_cells, "proteinUMAP_",
                                     "protein")
}
joint <- list(
  X_umap_wnn = c("wnn_umap", "wnnUMAP_"),
  X_umap_concat = c("concat_umap", "concatUMAP_"),
  X_concat_pca = c("concat_pca", "concatPC_"),
  X_mofa = c("mofa", "MOFA_")
)
for (key in names(joint)) {
  if (!is.null(obsm_rna[[key]])) {
    obj[[joint[[key]][[1]]]] <- reduction(obsm_rna[[key]], rna_cells, joint[[key]][[2]], "RNA")
  }
}

# A graph holds every cell of the object; cells without the modality have no neighbors. (With
# only the modality's own cells, subset() stops when it selects none of them, for example a
# sample without a protein image.)
graph <- function(m, assay, names = rna_cells) {
  m <- as(as(m, "TsparseMatrix"), "generalMatrix")
  at <- match(names, cells)
  m <- sparseMatrix(i = at[m@i + 1L], j = at[m@j + 1L], x = m@x,
                    dims = rep(length(cells), 2), dimnames = list(cells, cells))
  g <- as.Graph(m)
  DefaultAssay(g) <- assay
  g
}
for (name in c("connectivities", "distances")) {
  if (!is.null(rna) && !is.null(rna$obsp[[name]])) obj[[paste0("RNA_", name)]] <- graph(rna$obsp[[name]], "RNA")
  if (!is.null(protein) && !is.null(protein$obsp[[name]])) {
    obj[[paste0("protein_", name)]] <- graph(protein$obsp[[name]], "protein", protein_cells)
  }
}
if (!is.null(rna) && !is.null(rna$obsp[["wnn_connectivities"]])) {
  obj[["wnn_connectivities"]] <- graph(rna$obsp[["wnn_connectivities"]], "RNA")
}

progress("Adding centroids and outlines")
# ---- Fields of view: centroids and outlines per sample -----------------------------------
outlines_file <- file.path(export_dir, "outlines.h5")
read_vertices <- function(kind) {
  groups <- h5ls(outlines_file)
  if (!(kind %in% groups$name)) return(NULL)
  data.frame(
    cell = cells[as.integer(h5read(outlines_file, paste0(kind, "/cell")))],
    x = as.numeric(h5read(outlines_file, paste0(kind, "/x"))),
    y = as.numeric(h5read(outlines_file, paste0(kind, "/y")))
  )
}
cell_vertices <- read_vertices("cell")
nucleus_vertices <- read_vertices("nucleus")
for (sample in unique(as.character(meta$sample_id))) {
  in_sample <- cells[as.character(meta$sample_id) == sample]
  coords <- list(centroids = CreateCentroids(data.frame(
    x = meta[in_sample, "centroid_x_um"], y = meta[in_sample, "centroid_y_um"], cell = in_sample
  )))
  # A segmentation holds the cells that have a usable outline; a cell whose outline was
  # degenerate keeps its centroid.
  if (!is.null(cell_vertices)) {
    v <- cell_vertices[cell_vertices$cell %in% in_sample, ]
    if (nrow(v) > 0) coords$segmentation <- CreateSegmentation(v)
  }
  if (!is.null(nucleus_vertices)) {
    v <- nucleus_vertices[nucleus_vertices$cell %in% in_sample, ]
    if (nrow(v) > 0) coords$nucleus <- CreateSegmentation(v)
  }
  progress("  field of view of ", sample)
  fov_assay <- if (all(in_sample %in% rna_cells)) "RNA" else "protein"
  fov <- CreateFOV(coords = coords, type = names(coords), assay = fov_assay)
  # Plots draw centroids by default, as in Seurat's own Xenium reader: for a whole section,
  # outlines with borders hide the colors. boundaries = "segmentation" draws the outlines
  # (best on a zoomed region, see Crop()).
  DefaultBoundary(fov) <- "centroids"
  obj[[make.names(paste0("fov_", sample))]] <- fov
}

Misc(obj, "anzu") <- (if (is.null(rna)) protein else rna)$uns[["anzu"]]
DefaultAssay(obj) <- main
# The main clustering: the joint one, or else the RNA clusters, or else the protein clusters.
clusterings <- c("joint_cluster", "rna_leiden", "protein_leiden")
Idents(obj) <- intersect(clusterings, colnames(obj[[]]))[[1]]

progress("Saving")
saveRDS(obj, output_rds)
progress("Wrote ", output_rds, " (", ncol(obj), " cells)")
