# One group, original trajectory script WITHOUT partitions: learn_graph(use_partition = F) gives one
# principal graph over all cells of the group, and every cell (not only partition 1) is used.
options(error=function() { traceback(20); quit(save='no',status=1,runLast=FALSE) })
task <- commandArgs(trailingOnly=TRUE)[1]
group <- commandArgs(trailingOnly=TRUE)[2]; setwd(file.path(task,'groups',group,'trajectory'))
stopifnot(as.character(packageVersion('monocle3'))=='1.3.1')
set.seed(20261117L)
lines <- readLines(file.path(task,'trajectory_group.R'))
cut <- grep('selected_cells <- names(pars[pars == 1])',lines,fixed=TRUE)
end <- grep('f = data.frame(PCA=all_path_cells_PCA)',lines,fixed=TRUE)
up <- grep('use_partition = T',lines,fixed=TRUE)
stopifnot(length(cut)==1,length(end)==1,length(up)==1,up<cut,end>cut)
lines[up] <- sub('use_partition = T','use_partition = F',lines[up],fixed=TRUE)
lines[cut] <- 'selected_cells <- names(pars)'
env <- new.env(parent=globalenv())
env$pooled_dir <- file.path(task,'groups',group,'inputs')
env$library <- function(package,...) {
  name <- as.character(substitute(package))
  if(identical(name,'devtools')) return(invisible(TRUE))
  base::library(name,character.only=TRUE,...)
}
eval(parse(text=lines[1:(end-1)]),envir=env)
cds <- env$cds
meta <- read.csv(file.path(env$pooled_dir,'cells.csv'),stringsAsFactors=FALSE)
pt <- monocle3::pseudotime(cds)
part <- monocle3::partitions(cds)
closest <- cds@principal_graph_aux$UMAP$pr_graph_cell_proj_closest_vertex
closest <- paste0('Y_',as.character(closest[meta$cell_id,1]))
cells <- data.frame(cell_id=meta$cell_id,partition=as.character(part[meta$cell_id]),
    pseudotime=as.numeric(pt[meta$cell_id]),selected=meta$cell_id %in% env$selected_cells,milestone=closest)
write.table(cells,'cell_monocle.tsv',sep='\t',row.names=FALSE,quote=FALSE)
paths <- do.call(rbind,lapply(seq_along(env$all_paths),function(i) {
  nodes <- env$all_paths[[i]]
  data.frame(path=i,node_position=seq_along(nodes),milestone=nodes)
}))
write.table(paths,'root_to_leaf_paths.tsv',sep='\t',row.names=FALSE,quote=FALSE)
points <- list()
for(segment in env$all_path_cells_PCA) for(point in segment) {
  i <- as.integer(point['path']); k <- as.integer(point['sep']); j <- as.integer(point['step'])
  nodes <- env$all_paths[[i]]
  deg <- igraph::degree(env$gr,v=nodes[2:length(nodes)],mode='all')
  key <- c(1,which(deg>2)+1,length(deg)+1)
  points[[length(points)+1L]] <- data.frame(path=i,segment=k,step=j,id=as.integer(point['id']),
      milestone=nodes[key[k]:key[k+1]][j],time=as.numeric(point['time']))
}
write.table(do.call(rbind,points),'milestone_points.tsv',sep='\t',row.names=FALSE,quote=FALSE)
cat('MONOCLE_COMPLETE nopartition paths',length(env$all_paths),'cells',sum(cells$selected),'components',igraph::components(env$gr)$no,'\n')
