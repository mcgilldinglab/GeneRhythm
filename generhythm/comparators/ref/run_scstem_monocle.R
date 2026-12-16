# Exact native scSTEM R Monocle3 + dynwrap + get_root_node(identical time_point=0) + path segmentation!
# Follows external/scSTEM/R/scSTEM.R lines 14-193 & 1080-1235 identically.
args <- commandArgs(trailingOnly = TRUE)
out_dir <- args[1]

suppressPackageStartupMessages({
  library(monocle3)
  library(Matrix)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
  library(igraph)
  library(dynwrap)
  library(SingleCellExperiment)
  library(jsonlite)
})

set.seed(0)
t0 <- proc.time()[["elapsed"]]
cat("Loading pooled matrix from", out_dir, "\n")
counts <- readMM(file.path(out_dir, "pooled.mtx"))
counts <- as(counts, "dgCMatrix")
cell_meta <- read.csv(file.path(out_dir, "cells.csv"), stringsAsFactors = FALSE)
gene_meta <- read.csv(file.path(out_dir, "genes.csv"), stringsAsFactors = FALSE)

rownames(counts) <- gene_meta$gene_id
colnames(counts) <- cell_meta$cell_id
rownames(gene_meta) <- gene_meta$gene_id
rownames(cell_meta) <- cell_meta$cell_id

nonzero <- Matrix::colSums(counts) > 0
if (any(!nonzero)) {
  cat(sprintf("Filtering %d zero-expression cells out of %d\n", sum(!nonzero), ncol(counts)))
  counts <- counts[, nonzero, drop = FALSE]
  cell_meta <- cell_meta[nonzero, , drop = FALSE]
}

cds <- new_cell_data_set(
  expression_data = counts,
  cell_metadata = cell_meta,
  gene_metadata = gene_meta
)

cat("Running Monocle3 preprocess_cds (num_dim=100, norm_method='none')...\n")
cds <- preprocess_cds(cds, num_dim = 100, norm_method = "none")
cat("Running UMAP...\n")
cds <- reduce_dimension(cds, reduction_method = "UMAP")
cat("Running cluster_cells & learn_graph...\n")
cds <- cluster_cells(cds, partition_qval = 0.001)
cds <- monocle3::learn_graph(cds, use_partition = TRUE, close_loop = FALSE)

# Exact scSTEM.R: take partition 1 (largest partition)
pars <- monocle3::partitions(cds)
largest_par <- names(which.max(table(pars)))
selected_cells <- names(pars[pars == largest_par])
tp_table <- cell_meta[selected_cells, , drop = FALSE]
cat(sprintf("Selected partition %s: %d / %d cells (all time_point == %d)\n",
            largest_par, length(selected_cells), ncol(cds), unique(tp_table$time_point)[1]))

gr_full <- monocle3::principal_graph(cds)[["UMAP"]]
closest_nodes <- paste0("Y_", as.character(cds@principal_graph_aux$UMAP$pr_graph_cell_proj_closest_vertex[selected_cells, ]))
comp_mem <- igraph::components(gr_full)$membership
selected_comp <- unique(comp_mem[unique(closest_nodes)])
selected_nodes <- names(comp_mem[comp_mem %in% selected_comp])

dimred <- SingleCellExperiment::reducedDim(cds, "UMAP")
colnames(dimred) <- c("comp_1", "comp_2")
dimred <- dimred[rownames(dimred) %in% selected_cells, , drop = FALSE]
dimred_milestones <- t(cds@principal_graph_aux$UMAP$dp_mst)
colnames(dimred_milestones) <- c("comp_1", "comp_2")
dimred_milestones <- dimred_milestones[rownames(dimred_milestones) %in% selected_nodes, , drop = FALSE]

milestone_network <- igraph::induced_subgraph(gr_full, v = selected_nodes) %>%
  igraph::as_data_frame() %>%
  dplyr::transmute(
    from, to,
    length = sqrt(rowSums((dimred_milestones[from, , drop = FALSE] - dimred_milestones[to, , drop = FALSE])^2)),
    directed = FALSE
  )

milestone_percentages <- tibble::tibble(
  cell_id = selected_cells,
  milestone_id = closest_nodes,
  percentage = 1
)

traj <- dynwrap::wrap_data(cell_ids = selected_cells) %>%
  dynwrap::add_trajectory(
    milestone_ids = selected_nodes,
    milestone_network = milestone_network,
    milestone_percentages = milestone_percentages
  )

# Exact native scSTEM.R get_root_node(traj, tp_table) with identical time_point=0!
get_root_node <- function(traj, tp_table) {
  mp <- traj$milestone_percentages
  mp <- mp[with(mp, order(cell_id, percentage, decreasing = TRUE)), ]
  closest_ms <- mp[match(unique(mp$cell_id), mp$cell_id), ]
  for (tp in unique(sort(tp_table$time_point))) {
    tp_cell_ids <- tp_table[tp_table$time_point == tp, ]$cell_id
    if (any(tp_cell_ids %in% closest_ms$cell_id)) {
      root_id <- closest_ms[closest_ms$cell_id %in% tp_cell_ids, ]$milestone_id %>%
        table() %>%
        which.max() %>%
        names()
      return(root_id)
    }
  }
}

root_id <- get_root_node(traj, tp_table)
cat("Native scSTEM get_root_node (identical time_point=0) selected:", root_id, "\n")

cds <- monocle3::order_cells(cds, root_pr_nodes = root_id)
pt_vec <- monocle3::pseudotime(cds)[selected_cells]
traj <- dynwrap::add_pseudotime(traj, pt_vec) %>%
  dynwrap::add_root(root_milestone_id = root_id)

# Exact native scSTEM.R get_all_paths
gr <- igraph::graph_from_data_frame(traj$milestone_network, directed = FALSE, vertices = NULL)
deg_all <- igraph::degree(gr, mode = "all")
leaf_ids <- names(deg_all[deg_all == 1])
leaf_ids <- leaf_ids[!(leaf_ids %in% root_id)]
paths_raw <- igraph::shortest_paths(gr, root_id, leaf_ids, mode = "all")$vpath
all_paths <- list()
for (i in seq_along(paths_raw)) {
  if (length(paths_raw[[i]]) > 0 && igraph::as_ids(paths_raw[[i]])[1] == root_id) {
    all_paths[[leaf_ids[i]]] <- paths_raw[[i]]$name
  }
}
names(all_paths) <- paste0("path", seq_along(all_paths))
cat(sprintf("Found %d root-to-leaf paths\n", length(all_paths)))

mp <- traj$milestone_percentages
mp <- mp[with(mp, order(cell_id, percentage, decreasing = TRUE)), ]
closest_ms <- mp[match(unique(mp$cell_id), mp$cell_id), ]

# Exact native scSTEM.R lines 1185-1234 path segmentation!
all_path_cells <- list()
path_stats <- list()
for (i in seq_along(all_paths)) {
  path_nodes <- all_paths[[i]]
  path_cells <- list()
  deg <- igraph::degree(gr, v = path_nodes[2:length(path_nodes)], mode = "all")
  key_node_pos <- c(1, which(deg > 2) + 1, length(deg) + 1)
  if (length(key_node_pos) <= 1) {
    next
  } else if (length(key_node_pos) == 2) {
    nodes <- path_nodes[key_node_pos[1]:key_node_pos[2]]
    cells <- closest_ms$cell_id[closest_ms$milestone_id %in% nodes]
    pt <- sort(traj$pseudotime[cells])
    pt <- pt[is.finite(pt)]
    if (length(pt) < 3) next
    key_pos <- as.integer(quantile(seq_along(pt), probs = c(0, 1/3, 2/3, 1)))
    key_pos[1] <- 1L
    for (k in 1:(length(key_pos) - 1)) {
      path_cells[[k]] <- names(pt[key_pos[k]:key_pos[k + 1]])
    }
  } else if (length(key_node_pos) == 3) {
    for (k in 1:(length(key_node_pos) - 1)) {
      nodes <- path_nodes[key_node_pos[k]:key_node_pos[k + 1]]
      cells <- closest_ms$cell_id[closest_ms$milestone_id %in% nodes]
      pt <- sort(traj$pseudotime[cells])
      pt <- pt[is.finite(pt)]
      if (length(pt) < 2) next
      med_pos <- as.integer(median(seq_along(pt)))
      path_cells[[length(path_cells) + 1]] <- names(pt[1:med_pos])
      path_cells[[length(path_cells) + 1]] <- names(pt[(med_pos + 1):length(pt)])
    }
  } else {
    for (k in 1:(length(key_node_pos) - 1)) {
      nodes <- path_nodes[key_node_pos[k]:key_node_pos[k + 1]]
      cells <- closest_ms$cell_id[closest_ms$milestone_id %in% nodes]
      if (length(cells) > 0) {
        path_cells[[length(path_cells) + 1]] <- cells
      }
    }
  }
  if (length(path_cells) >= 3) {
    pname <- names(all_paths)[i]
    all_path_cells[[pname]] <- path_cells
    n_tot <- sum(vapply(path_cells, length, integer(1)))
    path_stats[[pname]] <- list(path = pname, n_nodes = length(path_nodes), n_segments = length(path_cells), n_cells = n_tot)
  }
}

stopifnot(length(all_path_cells) > 0)
# Pick longest path (max n_segments, tie-break by max n_cells)
best_name <- names(all_path_cells)[order(
  vapply(path_stats, function(x) x$n_segments, integer(1)),
  vapply(path_stats, function(x) x$n_cells, integer(1)),
  decreasing = TRUE
)[1]]
best_segs <- all_path_cells[[best_name]]
cat(sprintf("Best path %s: %d segments, %d cells\n", best_name, length(best_segs), path_stats[[best_name]]$n_cells))

# Compute exact scSTEM get_stem_input(..., metric='mean') matrix: genes x segments
mat_seg <- do.call(cbind, lapply(best_segs, function(cids) Matrix::rowMeans(counts[, cids, drop = FALSE])))
colnames(mat_seg) <- paste0("segment", seq_len(ncol(mat_seg)))
out_df <- cbind(gene = rownames(counts), as.data.frame(mat_seg))
write.table(out_df, file = file.path(out_dir, "scstem_pseudotime_matrix.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

# Also compute 10 equal-pseudotime-bin matrix on the same best path for sensitivity reference
best_nodes <- all_paths[[best_name]]
best_cells <- closest_ms$cell_id[closest_ms$milestone_id %in% best_nodes]
pt_b <- traj$pseudotime[best_cells]
pt_b <- pt_b[is.finite(pt_b)]
edges <- seq(min(pt_b), max(pt_b), length.out = 11)
bidx <- pmin(pmax(findInterval(pt_b, edges, rightmost.closed = TRUE), 1L), 10L)
mat_10 <- do.call(cbind, lapply(1:10, function(b) {
  cs <- names(pt_b)[bidx == b]
  if (length(cs) == 0) rep(0.0, nrow(counts)) else Matrix::rowMeans(counts[, cs, drop = FALSE])
}))
colnames(mat_10) <- paste0("bin", 1:10)
write.table(cbind(gene = rownames(counts), as.data.frame(mat_10)),
            file = file.path(out_dir, "scstem_10bin_matrix.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

diag <- list(
  out_dir = out_dir,
  n_total_cells = ncol(cds),
  largest_partition = largest_par,
  n_selected_cells = length(selected_cells),
  root_id = root_id,
  n_paths_valid = length(all_path_cells),
  best_path = path_stats[[best_name]],
  seconds = round(proc.time()[["elapsed"]] - t0, 1)
)
writeLines(toJSON(diag, auto_unbox = TRUE, pretty = TRUE), file.path(out_dir, "trajectory_diagnostics.json"))
writeLines("passed", file.path(out_dir, "TRAJ_DONE"))
cat("TRAJ_DONE in", diag$seconds, "s\n")
