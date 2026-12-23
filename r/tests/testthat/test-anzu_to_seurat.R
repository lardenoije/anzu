# Tests of the Seurat object built by anzu_to_seurat.R from a synthetic export.
#
# The Python test tests/integration/test_m7_commands.py builds the export from synthetic
# data, runs the R script, and then runs these tests with two environment variables:
#   ANZU_TEST_RDS       the Seurat object (.rds)
#   ANZU_TEST_EXPECTED  a JSON file with numbers read from the same run's anzu.h5mu
# Without them (for example when testthat runs on its own), the tests are skipped.

rds <- Sys.getenv("ANZU_TEST_RDS")
expected_file <- Sys.getenv("ANZU_TEST_EXPECTED")
have_inputs <- nzchar(rds) && file.exists(rds) && nzchar(expected_file)

if (have_inputs) {
  suppressPackageStartupMessages({
    library(Seurat)
    library(SeuratObject)
  })
  obj <- readRDS(rds)
  expected <- jsonlite::fromJSON(expected_file)
}

test_that("cells are named by cell key and match the MuData file", {
  skip_if_not(have_inputs, "no export to test (run the Python test)")
  expect_equal(ncol(obj), expected$n_cells)
  expect_equal(head(colnames(obj), 5), expected$cells)
  # Cell keys are "<sample_id>:<cell_id>", never positional suffixes.
  expect_true(all(grepl("^[^:]+:.+$", colnames(obj))))
  expect_equal(sort(unique(as.character(obj$sample_id))), sort(expected$samples))
})

test_that("both assays have their layers", {
  skip_if_not(have_inputs)
  expect_setequal(Assays(obj), c("RNA", "protein"))
  expect_equal(nrow(obj[["RNA"]]), expected$genes)
  expect_true(all(c("counts", "data") %in% Layers(obj[["RNA"]])))
  expect_true(all(c("counts", "data", "mean_cell", "mean_nucleus", "mean_cytoplasm") %in%
                    Layers(obj[["protein"]])))
  expect_equal(rownames(obj[["protein"]]), gsub("_", "-", expected$channels))
  # RNA counts are whole numbers; normalized values are log1p of scaled counts (>= 0).
  counts <- LayerData(obj, assay = "RNA", layer = "counts")
  expect_true(all(counts@x == round(counts@x)))
  expect_true(all(LayerData(obj, assay = "RNA", layer = "data")@x >= 0))
})

test_that("every clustering is in the metadata as a factor", {
  skip_if_not(have_inputs)
  for (column in c("rna_leiden", "protein_leiden", "joint_cluster")) {
    expect_true(column %in% colnames(obj[[]]), info = column)
    expect_true(is.factor(obj[[column, drop = TRUE]]), info = column)
  }
  expect_equal(nlevels(droplevels(obj$joint_cluster)), expected$joint_clusters)
  expect_identical(as.character(Idents(obj)), as.character(obj$joint_cluster))
})

test_that("reductions and graphs are present", {
  skip_if_not(have_inputs)
  expect_true(all(c("pca", "protein_pca") %in% Reductions(obj)))
  expect_true(all(c("RNA_connectivities", "protein_connectivities") %in% Graphs(obj)))
  expect_equal(rownames(Embeddings(obj, "pca")), colnames(obj))
})

test_that("each sample has a field of view with centroids and outlines in µm", {
  skip_if_not(have_inputs)
  fovs <- Images(obj)
  expect_setequal(fovs, make.names(paste0("fov_", expected$samples)))
  first <- colnames(obj)[1]
  sample <- as.character(obj$sample_id[1])
  fov <- obj[[make.names(paste0("fov_", sample))]]
  expect_true(all(c("centroids", "segmentation", "nucleus") %in% names(fov)))
  expect_equal(DefaultBoundary(fov), "centroids")
  centroids <- GetTissueCoordinates(fov[["centroids"]])
  row <- centroids[centroids$cell == first, ]
  expect_equal(c(row$x, row$y), expected$first_cell_centroid, tolerance = 1e-4)
  # The cell's outline surrounds its centroid.
  outline <- GetTissueCoordinates(fov[["segmentation"]])
  outline <- outline[outline$cell == first, ]
  expect_gt(nrow(outline), 3)
  expect_true(row$x > min(outline$x) && row$x < max(outline$x))
  expect_true(row$y > min(outline$y) && row$y < max(outline$y))
  # The usual spatial plot works.
  expect_s3_class(ImageDimPlot(obj, fov = make.names(paste0("fov_", sample))), "ggplot")
})
