"""Normalisation and the feature filter: the ONLY place any pipeline selects genes or peaks.

Rule (project spec, row "Genes"), identical for every dataset:
  1. log1p(1e4 x count / total counts of the cell over ALL features)  (`normalize_log1p`)
  2. drop features failing the Keep-Ribo QC (genes) or not on chr1..N/X/Y (peaks)            (`core.qc`, verbatim)
  3. drop features detected (count > 0) in fewer than 3 of the cells / spots entering HVG selection (Scanpy filter_genes(min_cells=3))
  4. Scanpy highly_variable_genes(flavor='seurat') on the log1p values of the SAME cells, both groups pooled, no labels;
     top n by dispersions_norm then means (2000 genes / 5000 peaks), returned in the ORIGINAL feature order.
`cells` comprises all cells or spots of the dataset file (passed via `D['X_hvg']` in `pipelines.features_for`); each downstream analysis then uses its target subset.
Steps 3-4 are the inline code of 02_t2d_keepribo.py / 01_spatial_keepribo.py / 01_prep_arsenic_keepribo.py, gathered here.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc

from .core.qc import clean_host_gene_mask, clean_atac_peak_mask

MIN_CELLS = 3
N_TOP = {'gene': 2000, 'peak': 5000}


def normalize_log1p(counts, lib=None):
    """Library-size normalize (1e4 scale factor) and log1p-transform; lib defaults to the all-feature total."""
    counts = sp.csr_matrix(counts)
    if lib is None:
        lib = np.asarray(counts.sum(1)).ravel()
    x = sp.diags((1e4 / np.maximum(lib, 1)).astype(np.float32)) @ counts.astype(np.float32)
    x = sp.csr_matrix(x)
    x.data = np.log1p(x.data)
    return x


def select_features(X_log, names, cells, kind='gene', chroms=None, n_top=None, qc_names=None):
    """Return (column positions of the selected features in original order, QC report).

    X_log: cells x features log1p matrix (all features); names: feature names; cells: rows entering the analysis;
    kind: 'gene' (Keep-Ribo QC) or 'peak' (canonical chromosomes, `chroms` = chromosome of each peak);
    qc_names: gene symbols for the QC when `names` are identifiers (MOCA: Ensembl IDs, QC on gene_short_name)."""
    names = np.asarray(names).astype(str)
    Xc = sp.csr_matrix(X_log)[np.asarray(cells)]
    if kind == 'gene':
        qc, stats = clean_host_gene_mask(names if qc_names is None else qc_names)
    elif kind == 'peak':
        qc, stats = clean_atac_peak_mask(chroms)
    else:
        raise ValueError(kind)
    detected = np.asarray((Xc > 0).sum(0)).ravel() >= MIN_CELLS
    elig = np.flatnonzero(qc & detected)
    n_top = n_top or N_TOP[kind]
    a = ad.AnnData(Xc[:, elig].tocsr(), var=pd.DataFrame(index=names[elig]))
    sc.pp.highly_variable_genes(a, flavor='seurat', n_top_genes=n_top)
    top = a.var[a.var['highly_variable']].sort_values(['dispersions_norm', 'means'], ascending=[False, False]).head(n_top)
    sel = np.sort(a.var_names.get_indexer(top.index))
    stats = dict(stats, cells=int(Xc.shape[0]), detected_lt3=int((qc & ~detected).sum()), eligible=int(len(elig)), selected=int(len(sel)))
    return elig[sel], stats
