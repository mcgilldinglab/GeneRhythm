"""Longitudinal human T1D CD4+ T cells (ArrayExpress E-MTAB-15832; Figure 3).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/t1d_cd4/E-MTAB-15832.h5ad`` (raw counts,
sampling age in months).
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

CHILDREN = ['Pair3_Case', 'Pair3_Control', 'Pair5_Control', 'Pair6_Case', 'Pair6_Control', 'Pair7_Case']


def load():
    path = require_file(DATA / 't1d_cd4/E-MTAB-15832.h5ad', 't1d')
    a = ad.read_h5ad(path)
    Xa = sp.csr_matrix(a.X).astype(np.float32)
    a = a[a.obs.child_id.isin(CHILDREN).to_numpy()].copy()
    obs = pd.DataFrame(
        {
            'donor': a.obs.child_id.astype(str).to_numpy(),
            'time': a.obs.age_months.to_numpy(float),
            'group': 'case',
            'sample': a.obs.sample_id.astype(str).to_numpy(),
        },
        index=a.obs_names.astype(str),
    )
    return dict(
        X=sp.csr_matrix(a.X).astype(np.float32),
        X_hvg=Xa,
        is_log=False,
        features=a.var_names.astype(str).to_numpy(),
        kind='gene',
        obs=obs,
        species='human',
        ppi_files=PPI['human'],
    )
