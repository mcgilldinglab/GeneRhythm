"""Paired scRNA-seq + scATAC-seq of mouse atherosclerotic plaque immune cells under arsenic exposure (GEO GSE240753; Figure 5G-5L).

Reads standardized ``.h5ad`` files from ``$GENERHYTHM_DATA/arsenic_multiome/``
(build via ``python -m datasets.prepare --dataset arsenic``). Optional Ensembl GRCm38 GTF path
can be configured via ``GENERHYTHM_MOUSE_GTF`` (default: ``$GENERHYTHM_DATA/arsenic_multiome/Mus_musculus.GRCm38.102.gtf``).
"""
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

GTF = Path(os.environ.get('GENERHYTHM_MOUSE_GTF', DATA / 'arsenic_multiome/Mus_musculus.GRCm38.102.gtf'))


def load():
    rna_path = require_file(DATA / 'arsenic_multiome/arsenic_rna.h5ad', 'arsenic')
    atac_path = require_file(DATA / 'arsenic_multiome/arsenic_atac.h5ad', 'arsenic')
    rna = ad.read_h5ad(rna_path)
    atac = ad.read_h5ad(atac_path)
    obs = pd.DataFrame(
        {'group': rna.obs['group'].astype(str).to_numpy(), 'donor': rna.obs['donor'].astype(str).to_numpy()},
        index=rna.obs_names.astype(str),
    )
    return dict(
        rna=dict(
            X=sp.csr_matrix(rna.X).astype(np.float32),
            is_log=False,
            features=rna.var_names.astype(str).to_numpy(),
            kind='gene',
            obs=obs,
            species='mouse',
            ppi_files=PPI['mouse'],
            endpoint='full_power',
        ),
        atac=dict(
            X=sp.csr_matrix(atac.X).astype(np.float32),
            is_log=False,
            features=atac.var_names.astype(str).to_numpy(),
            kind='peak',
            obs=obs,
            species='mouse',
            endpoint='full_power',
            gtf=str(GTF),
        ),
    )
