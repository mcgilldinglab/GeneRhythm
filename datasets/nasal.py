"""Human SARS-CoV-2 challenge nasal epithelium cells (Figures 2 and 3; 7 visits D-1 to D14).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/covid19_nasal/challenge_nasal.h5ad``
(library-size normalized and log1p-transformed).
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

TIMES = {'D-1': -1.0, 'D1': 1.0, 'D3': 3.0, 'D5': 5.0, 'D7': 7.0, 'D10': 10.0, 'D14': 14.0}


def load():
    path = require_file(DATA / 'covid19_nasal/challenge_nasal.h5ad', 'nasal')
    a = ad.read_h5ad(path)
    allv = np.isin(a.obs.time_point.astype(str).to_numpy(), list(TIMES))
    assert allv.all(), 'Expected the 7 longitudinal challenge visits (D-1 through D14).'
    keep = a.obs.covid_status.astype(str).to_numpy() == 'Sustained infection'
    o = a.obs.loc[keep]
    obs = pd.DataFrame(
        {
            'donor': o.patient_id.astype(str).to_numpy(),
            'time': [TIMES[v] for v in o.time_point.astype(str)],
            'group': 'case',
            'cell_type': o.cell_type.astype(str).to_numpy(),
        },
        index=o.index.astype(str),
    )
    Xa = sp.csr_matrix(a.X).astype(np.float32)
    return dict(
        X=Xa[keep].tocsr(),
        X_hvg=Xa[keep].tocsr(),
        is_log=True,
        features=a.var_names.astype(str).to_numpy(),
        kind='gene',
        obs=obs,
        species='human',
        ppi_files=PPI['human'],
    )
