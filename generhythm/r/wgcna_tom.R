# WGCNA topological overlap of one simulated dataset, with the exact settings of wgcna_seedable.R / blockwiseModules defaults
# (unsigned adjacency, signed TOM, TOMDenom "min", Pearson, the soft power that run chose). Usage: tom.R input.tsv power out.bin genes_out.txt
suppressPackageStartupMessages(library(WGCNA)); disableWGCNAThreads(); options(stringsAsFactors = FALSE)
a <- commandArgs(TRUE)
input <- read.delim(a[[1]], check.names = FALSE)
datExpr <- t(as.matrix(input[, -1, drop = FALSE])); storage.mode(datExpr) <- "double"; colnames(datExpr) <- as.character(input[[1]])
good <- goodSamplesGenes(datExpr, verbose = 0)
if (!good$allOK) datExpr <- datExpr[good$goodSamples, good$goodGenes, drop = FALSE]
tom <- TOMsimilarityFromExpr(datExpr, power = as.numeric(a[[2]]), networkType = "unsigned", TOMType = "signed", TOMDenom = "min", corType = "pearson", verbose = 0)
writeBin(as.numeric(tom), a[[3]], size = 4); writeLines(colnames(datExpr), a[[4]])
