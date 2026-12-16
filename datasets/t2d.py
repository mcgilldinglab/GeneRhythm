"""Human type 2 diabetes adipose stromal vascular fraction cells (GEO GSE129363; Figures 3 and 4).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/t2d_adipose/GSE129363_t2d.h5ad`` (raw counts;
``obs['group']`` in ``{'case', 'control'}`` and ``obs['donor']``). Chronic metabolic endpoint: ``low_power``.
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file


def load():
    path = require_file(DATA / 't2d_adipose/GSE129363_t2d.h5ad', 't2d')
    a = ad.read_h5ad(path)
    if 'group' in a.obs:
        grp = a.obs['group'].astype(str).to_numpy()
    else:
        grp = np.where(a.obs['Condition'].astype(str).eq('Diabetic'), 'case', 'control')
    obs = pd.DataFrame(
        {'group': grp, 'donor': a.obs['donor'].astype(str).to_numpy()},
        index=a.obs_names.astype(str),
    )
    return dict(
        X=sp.csr_matrix(a.X).astype(np.float32),
        is_log=False,
        features=a.var_names.astype(str).to_numpy(),
        kind='gene',
        obs=obs,
        species='human',
        ppi_files=PPI['human'],
        endpoint='low_power',
    )
