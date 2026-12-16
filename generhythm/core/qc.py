"""Pre-HVG gene / peak QC (Keep-Ribo).

Core reference implementation for GeneRhythm."""
import re
import numpy as np
import pandas as pd


CLONE_PAT = re.compile(
    r'^(AC|AL|AP|BX|CR|CT|CU|FO|FP|AF)\d+\.\d+$'
    r'|^(RP\d+|KB|GS1|CTB|CTC|CTD|LA16c|LLNLR)-[0-9A-Za-z]+\.\d+$'
)


MT_ONLY_PAT = re.compile(r'^MT-', re.I)


VIRAL_AB_PREFIXES = ('viral-', 'viral_', 'sars', 'ab-', 'ab_')


CANON_CHR_PAT = re.compile(r'^chr(\d+|X|Y)$')


def clean_host_gene_mask(gene_names):
    """Return boolean mask of clean, unique nuclear host genes eligible for HVG selection."""
    names = np.asarray([str(g) for g in gene_names])
    is_viral_ab = np.array([g.lower().startswith(VIRAL_AB_PREFIXES) for g in names], dtype=bool)
    is_mt = np.array([bool(MT_ONLY_PAT.match(g)) for g in names], dtype=bool)
    is_clone = np.array([bool(CLONE_PAT.match(g)) for g in names], dtype=bool)
    is_dup = pd.Series(names).duplicated(keep='first').to_numpy()
    keep = (~is_viral_ab) & (~is_mt) & (~is_clone) & (~is_dup)
    stats = dict(
        total=int(len(names)), viral_ab=int(is_viral_ab.sum()), mt=int(is_mt.sum()),
        clones=int(is_clone.sum()), dups=int(is_dup.sum()), retained=int(keep.sum()),
    )
    return keep, stats


def clean_atac_peak_mask(chroms):
    """Return boolean mask of scATAC-seq peaks on canonical nuclear chromosomes."""
    ch = np.asarray([str(c) for c in chroms])
    keep = np.array([bool(CANON_CHR_PAT.match(c)) for c in ch], dtype=bool)
    stats = dict(total=int(len(ch)), non_canonical=int((~keep).sum()), retained=int(keep.sum()))
    return keep, stats
