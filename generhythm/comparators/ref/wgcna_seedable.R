#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) {
  stop("Usage: run_wgcna_modules.R input.tsv modules.tsv diagnostics.json")
}

suppressPackageStartupMessages({
  library(WGCNA)
  library(jsonlite)
})
options(stringsAsFactors = FALSE)
disableWGCNAThreads()

input <- read.delim(args[[1]], check.names = FALSE, stringsAsFactors = FALSE)
feature_names <- as.character(input[[1]])
datExpr <- t(as.matrix(input[, -1, drop = FALSE]))
storage.mode(datExpr) <- "double"
colnames(datExpr) <- feature_names

good <- goodSamplesGenes(datExpr, verbose = 0)
if (!good$allOK) {
  datExpr <- datExpr[good$goodSamples, good$goodGenes, drop = FALSE]
}
if (nrow(datExpr) < 4 || ncol(datExpr) < 3) {
  stop("WGCNA requires at least four observations and three usable features")
}

powers <- c(1:10, seq(12, 20, by = 2))
soft <- suppressWarnings(pickSoftThreshold(
  datExpr,
  powerVector = powers,
  networkType = "unsigned",
  verbose = 0
))
fit <- soft$fitIndices
eligible <- fit$Power[is.finite(fit$SFT.R.sq) & fit$SFT.R.sq >= 0.80]
if (length(eligible)) {
  power <- min(eligible)
  power_rule <- "first power with signed scale-free fit R2 >= 0.80"
} else {
  usable <- fit[is.finite(fit$SFT.R.sq), , drop = FALSE]
  if (!nrow(usable)) stop("WGCNA could not estimate a usable soft-threshold power")
  power <- usable$Power[which.max(usable$SFT.R.sq)]
  power_rule <- "maximum available signed scale-free fit R2"
}

set.seed(as.integer(Sys.getenv("GR_REPEAT_SEED")))
modules <- blockwiseModules(
  datExpr,
  power = power,
  numericLabels = FALSE,
  randomSeed = as.integer(Sys.getenv("GR_REPEAT_SEED")),
  verbose = 0
)
colors <- as.character(modules$colors)
result <- data.frame(feature = colnames(datExpr), module = colors)
write.table(result, args[[2]], sep = "\t", quote = FALSE, row.names = FALSE)

diagnostics <- list(
  wgcna_version = as.character(packageVersion("WGCNA")),
  dynamic_tree_cut_version = as.character(packageVersion("dynamicTreeCut")),
  soft_threshold_power = as.integer(power),
  soft_threshold_rule = power_rule,
  scale_free_target_r2 = 0.80,
  network_type = "unsigned",
  tom_type = "signed (blockwiseModules default)",
  module_detection = "blockwiseModules dynamic tree cut",
  minimum_module_size = min(20, ncol(datExpr) / 2),
  merge_cut_height = 0.15,
  n_good_observations = nrow(datExpr),
  n_good_features = ncol(datExpr),
  n_native_modules_excluding_grey = length(setdiff(unique(colors), "grey")),
  n_grey_unassigned = sum(colors == "grey"),
  cluster_count_was_predefined = FALSE
)
write_json(diagnostics, args[[3]], pretty = TRUE, auto_unbox = TRUE)
