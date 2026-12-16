"""Mouse embryonic neural crest cells (MOCA GSE119945, Neural crest 2 trajectory; Figures 2 and 3).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/mouse_neural/GSE119945_neural_crest.h5ad``
(build via ``python -m datasets.prepare --dataset neural``).
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file


def load():
    path = require_file(DATA / 'mouse_neural/GSE119945_neural_crest.h5ad', 'neural')
    a = ad.read_h5ad(path)
    obs = pd.DataFrame(
        {
            'donor': a.obs['donor'].astype(str).to_numpy(),
            'group': a.obs['group'].astype(str).to_numpy() if 'group' in a.obs else 'case',
        },
        index=a.obs_names.astype(str),
    )
    qc_names = a.var['gene_symbol'].astype(str).to_numpy() if 'gene_symbol' in a.var else a.var_names.astype(str).to_numpy()
    return dict(
        X=sp.csr_matrix(a.X).astype(np.float32),
        is_log=False,
        features=a.var_names.astype(str).to_numpy(),
        qc_names=qc_names,
        kind='gene',
        obs=obs,
        species='mouse',
        ppi_files=PPI['mouse'],
    )
