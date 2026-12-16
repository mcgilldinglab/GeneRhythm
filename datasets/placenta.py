"""Mouse placenta trophoblast development (GEO GSE156125; Figures S1 and S2).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/mouse_placenta/GSE156125_placenta.h5ad``
(build via ``python -m datasets.prepare --dataset placenta``).
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file


def load():
    path = require_file(DATA / 'mouse_placenta/GSE156125_placenta.h5ad', 'placenta')
    a = ad.read_h5ad(path)
    obs = pd.DataFrame(
        {
            'donor': a.obs['donor'].astype(str).to_numpy() if 'donor' in a.obs else 'placenta',
            'group': 'case',
            'time': a.obs['time'].to_numpy(float),
        },
        index=a.obs_names.astype(str),
    )
    return dict(
        X=sp.csr_matrix(a.X).astype(np.float32),
        is_log=False,
        features=a.var_names.astype(str).to_numpy(),
        kind='gene',
        obs=obs,
        species='mouse',
        ppi_files=PPI['mouse'],
    )
