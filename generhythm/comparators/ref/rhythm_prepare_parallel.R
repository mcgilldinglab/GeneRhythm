#!/usr/bin/env Rscript

# Official rhythm engines plus an explicit fixed-K adapter for an all-feature
# clustering benchmark. The adapter is necessary because JTK_CYCLE and
# MetaCycle return rhythmicity statistics rather than cluster labels, while
# Oscope's native clustering first filters candidate oscillatory features.

suppressPackageStartupMessages({
  library(MetaCycle)
  library(Oscope)
  library(cluster)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 6) {
  stop("usage: input.csv output_dir K min_period max_period seed")
}
input_path <- args[[1]]
output_dir <- args[[2]]
k <- as.integer(args[[3]])
min_period <- as.numeric(args[[4]])
max_period <- as.numeric(args[[5]])
seed <- as.integer(args[[6]])
cores <- as.integer(Sys.getenv('GR_RHYTHM_CORES','1'))
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

input <- read.csv(input_path, check.names = FALSE, stringsAsFactors = FALSE)
feature <- as.character(input[[1]])
values <- as.matrix(input[, -1, drop = FALSE])
storage.mode(values) <- "double"
rownames(values) <- feature
times <- as.numeric(colnames(values))
if (any(!is.finite(times)) || any(diff(times) <= 0)) {
  stop("expression column names must be finite, strictly increasing coordinates")
}
# MetaCycle requires non-negative time coordinates.  A constant origin shift
# preserves every physical interval (e.g. COVID day -1 becomes day 0 while the
# remaining schedule is shifted by the same +1 day).
time_origin_shift <- if (min(times) < 0) -min(times) else 0
times <- times + time_origin_shift
if (nrow(values) <= k || ncol(values) < 5 || any(!is.finite(values))) {
  stop("adapter requires >K complete features and at least five observations")
}

safe_numeric <- function(x, fallback = 0) {
  x <- as.numeric(x)
  x[!is.finite(x)] <- fallback
  x
}

standardize_columns <- function(x) {
  x <- as.matrix(x)
  for (j in seq_len(ncol(x))) {
    center <- median(x[, j], na.rm = TRUE)
    spread <- mad(x[, j], center = center, constant = 1, na.rm = TRUE)
    if (!is.finite(spread) || spread < 1e-12) spread <- sd(x[, j], na.rm = TRUE)
    if (!is.finite(spread) || spread < 1e-12) spread <- 1
    x[, j] <- (x[, j] - center) / spread
  }
  x[!is.finite(x)] <- 0
  x
}

phase_pair <- function(phase, period) {
  period <- pmax(safe_numeric(period, 1), 1e-8)
  angle <- 2 * pi * safe_numeric(phase, 0) / period
  cbind(sin(angle), cos(angle))
}

cluster_embedding <- function(embedding, seed) {
  set.seed(seed)
  stats::kmeans(
    standardize_columns(embedding), centers = k, nstart = 50,
    iter.max = 200, algorithm = "Hartigan-Wong"
  )$cluster - 1L
}

# JTK_CYCLE requires a regular grid. Preserve the observed columns but express
# their order as a visit index; do not pretend unequal physical intervals are
# equally spaced physical time. MetaCycle separately retains physical time via
# Lomb-Scargle when the supplied schedule is irregular.
meta_input <- data.frame(CycID = feature, values, check.names = FALSE)
meta_file <- file.path(output_dir, "method_input.csv")
write.csv(meta_input, meta_file, row.names = FALSE, quote = FALSE)
jtk_input <- meta_input
colnames(jtk_input)[-1] <- as.character(seq.int(0, ncol(values) - 1))
jtk_file <- file.path(output_dir, "jtk_ordinal_input.csv")
write.csv(jtk_input, jtk_file, row.names = FALSE, quote = FALSE)

resource_na <- file.exists('COVID_JTK_Resource_NA.json') &&
  basename(normalizePath(dirname(input_path))) == 'covid_pbmc'
if (resource_na) {
  resource_audit <- jsonlite::read_json('COVID_JTK_Resource_Audit.json', simplifyVector=TRUE)
  stopifnot(ncol(values) == resource_audit$n_observations,
    !resource_audit$fits_scheduled_memory,
    resource_audit$official_template_GiB > resource_audit$scheduled_memory_GiB)
  jtk_embedding <- matrix(NA_real_, nrow=nrow(values), ncol=7)
  colnames(jtk_embedding) <- c('log_period','phase_sin','phase_cos','log_amplitude',
    'significance','baseline','relative_amplitude')
  jtk_labels <- rep('unassigned', nrow(values))
  stopifnot(file.copy('COVID_JTK_Resource_NA.json', file.path(output_dir,'JTK_RESOURCE_NA.json')))
  cat('JTK_RESOURCE_PREFLIGHT_NA', resource_audit$official_template_GiB, 'GiB template lower bound\n')
} else {
jtk_result <- meta2d(
  infile = jtk_file, filestyle = "csv", timepoints = seq.int(0, ncol(values) - 1),
  minper = 2, maxper = ncol(values) - 1, cycMethod = "JTK",
  analysisStrategy = "auto", outputFile = FALSE, outIntegration = "both",
  parallelize = cores > 1, nCores = cores
)
jtk <- jtk_result$meta
jtk <- jtk[match(feature, jtk$CycID), , drop = FALSE]
jtk_embedding <- cbind(
  log_period = log1p(safe_numeric(jtk$JTK_period, min_period)),
  phase_pair(jtk$JTK_adjphase, jtk$JTK_period),
  log_amplitude = log1p(pmax(safe_numeric(jtk$JTK_amplitude, 0), 0)),
  significance = pmin(-log10(pmax(safe_numeric(jtk$JTK_pvalue, 1), 1e-300)), 50),
  baseline = safe_numeric(jtk$meta2d_Base, 0),
  relative_amplitude = safe_numeric(jtk$meta2d_rAMP, 0)
)
jtk_labels <- cluster_embedding(jtk_embedding, seed)
}

regular_schedule <- max(abs(diff(times) - median(diff(times)))) < 1e-8
meta_methods <- if (regular_schedule) c("JTK", "LS") else "LS"
meta_result <- meta2d(
  infile = meta_file, filestyle = "csv", timepoints = times,
  minper = min_period, maxper = max_period, cycMethod = meta_methods,
  analysisStrategy = "auto", outputFile = FALSE, outIntegration = "both",
  parallelize = cores > 1, nCores = cores
)
meta <- meta_result$meta
meta <- meta[match(feature, meta$CycID), , drop = FALSE]
if (regular_schedule) {
  meta_embedding <- cbind(
    integrated_log_period = log1p(safe_numeric(meta$meta2d_period, min_period)),
    phase_pair(meta$meta2d_phase, meta$meta2d_period),
    integrated_log_amplitude = log1p(pmax(safe_numeric(meta$meta2d_AMP, 0), 0)),
    integrated_significance = pmin(-log10(pmax(safe_numeric(meta$meta2d_pvalue, 1), 1e-300)), 50),
    baseline = safe_numeric(meta$meta2d_Base, 0),
    relative_amplitude = safe_numeric(meta$meta2d_rAMP, 0)
  )
} else {
  meta_embedding <- cbind(
    ls_log_period = log1p(safe_numeric(meta$LS_period, min_period)),
    phase_pair(meta$LS_adjphase, meta$LS_period),
    ls_log_amplitude = log1p(pmax(safe_numeric(meta$LS_amplitude, 0), 0)),
    ls_significance = pmin(-log10(pmax(safe_numeric(meta$LS_pvalue, 1), 1e-300)), 50),
    baseline = safe_numeric(meta$meta2d_Base, 0),
    relative_amplitude = safe_numeric(meta$meta2d_rAMP, 0)
  )
}
meta_labels <- cluster_embedding(meta_embedding, seed)

# Preserve all features for comparison: use Oscope's official sine distance,
# then apply fixed-K PAM directly instead of its candidate-gene threshold.
oscope_normalized <- NormForSine(values)
# Constant observed trajectories have Q95 == Q5 and therefore produce NaN in
# NormForSine.  Retain those features in the all-feature fixed-K benchmark by
# mapping their undefined shape to the neutral zero profile.  This does not
# create an oscillation and avoids silently dropping features from evaluation.
oscope_normalized[!is.finite(oscope_normalized)] <- 0
oscope_result <- OscopeSine(oscope_normalized, parallel = cores > 1,
  parallelParam = if(cores>1) BiocParallel::MulticoreParam(workers=cores,RNGseed=seed) else NULL)
oscope_distance <- as.dist((oscope_result$DiffMat + t(oscope_result$DiffMat)) / 2)
export_connection <- gzfile(file.path(output_dir,"oscope_distance.csv.gz"),"wt")
write.csv(as.matrix(oscope_distance), export_connection, row.names=FALSE, quote=FALSE)
close(export_connection)
set.seed(seed)
oscope_labels <- as.integer(
  cluster::pam(oscope_distance, k = k, diss = TRUE, cluster.only = TRUE)
) - 1L

labels <- data.frame(
  feature = feature,
  jtk_cycle_fixed_k = as.integer(jtk_labels),
  metacycle_fixed_k = as.integer(meta_labels),
  oscope_fixed_k = as.integer(oscope_labels),
  stringsAsFactors = FALSE
)
write.csv(labels, file.path(output_dir, "method_cluster_labels.csv"), row.names = FALSE)
write.csv(data.frame(feature = feature, jtk_embedding, check.names = FALSE),
          file.path(output_dir, "jtk_cycle_adapter_features.csv"), row.names = FALSE)
write.csv(data.frame(feature = feature, meta_embedding, check.names = FALSE),
          file.path(output_dir, "metacycle_adapter_features.csv"), row.names = FALSE)

diagnostics <- data.frame(
  method = c("JTK_CYCLE", "MetaCycle", "Oscope"),
  official_core = c("MetaCycle JTK engine", "MetaCycle JTK+LS integration", "Oscope sine distance"),
  fixed_k_adapter = c("K-means on rhythm statistics", "K-means on integrated rhythm statistics", "PAM on sine distance"),
  k = k,
  n_features = nrow(values),
  n_observations = ncol(values),
  min_period = min_period,
  max_period = max_period,
  seed = seed,
  time_origin_shift = time_origin_shift,
  time_handling = c(
    "ordinal visit index because JTK requires a regular grid",
    if (regular_schedule) "physical time; JTK+LS integration" else "physical time; LS for irregular schedule",
    "ordered observations; Oscope has no physical-time input"
  ),
  stringsAsFactors = FALSE
)
diagnostics$execution_status <- c(if(resource_na) 'resource_preflight_not_run' else 'completed', 'completed', 'completed')
write.csv(diagnostics, file.path(output_dir, "method_adapter_diagnostics.csv"), row.names = FALSE)
writeLines("complete", file.path(output_dir, "OFFICIAL_METHOD_ADAPTERS_COMPLETE"))
