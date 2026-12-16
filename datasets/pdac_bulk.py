"""Eight strictly independent public PDAC bulk survival cohorts (Figure 6F & Figure S12).

Cohorts (n = 1,068 patients, 669 death events; zero cross-cohort sample overlap):
  1. TCGA-PAAD        (n = 181, 94 events)
  2. Puleo-EMTAB6134  (n = 288, 181 events)
  3. Yang-GSE183795   (n = 134, 86 events)
  4. CPTAC-PDAC       (n = 134, 76 events)
  5. Moffitt-GSE71729 (n = 123, 83 events)
  6. ICGC-QCMG        (n = 94, 62 events)
  7. Chen-GSE57495    (n = 63, 42 events)
  8. Kirby-GSE79668   (n = 51, 45 events)

Reads standardized per-cohort ``.h5ad`` files from ``$GENERHYTHM_DATA/pdac_bulk/<cohort>.h5ad``
where ``adata.X`` is samples x genes and ``adata.obs`` contains ``time_days`` and ``event`` (0/1).
"""
import anndata as ad
import numpy as np
import pandas as pd

from . import DATA, require_file

ORDER = [
    'TCGA-PAAD',
    'Puleo-EMTAB6134',
    'Yang-GSE183795',
    'CPTAC-PDAC',
    'Moffitt-GSE71729',
    'ICGC-QCMG',
    'Chen-GSE57495',
    'Kirby-GSE79668',
]


def load():
    cohorts = {}
    for name in ORDER:
        path = require_file(DATA / 'pdac_bulk' / f'{name}.h5ad', 'pdac_bulk')
        a = ad.read_h5ad(path)
        mat = a.X.toarray() if hasattr(a.X, 'toarray') else np.asarray(a.X, dtype=float)
        df = pd.DataFrame(mat, index=a.obs_names.astype(str), columns=a.var_names.astype(str))
        cohorts[name] = dict(
            X=df,
            T=a.obs['time_days'].to_numpy(float),
            E=a.obs['event'].to_numpy(int),
        )
    return dict(cohorts=cohorts, order=list(ORDER))
