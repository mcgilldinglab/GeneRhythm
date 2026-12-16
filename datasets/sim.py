"""Simulated pseudotime benchmark datasets (Figure 3D & Figure S4D-S4F).

Reads simulated count ``.h5ad`` (or raw simulation folder) from ``$GENERHYTHM_DATA/simulations/``
selected via the environment variable ``GR_SIM_SEED`` (default ``8101``; seeds ``8101``--``8110``).
"""
import os

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

SIM_DIR = DATA / 'simulations'
PANEL = SIM_DIR / 'panel.tsv'


def truth(seed):
    """True planted module label of each gene in panel order for simulation ``seed``."""
    seed = int(seed)
    candidates = [
        SIM_DIR / f'sim_{seed}_truth.tsv',
        SIM_DIR / f'sim_{seed}_PPI_associated/HIDDEN_Gene_Truth.tsv',
        SIM_DIR / f'seed_{seed}/HIDDEN_Gene_Truth.tsv',
    ]
    path = next((p for p in candidates if p.exists()), candidates[0])
    h = pd.read_csv(require_file(path, 'sim'), sep='\t')
    return h['true_module'].astype(str).to_numpy()


def load(seed=None):
    seed = int(seed if seed is not None else os.environ.get('GR_SIM_SEED', 8101))
    sim_dir = DATA / 'simulations'
    h5ad_path = sim_dir / f'sim_{seed}.h5ad'
    if h5ad_path.exists():
        a = ad.read_h5ad(h5ad_path)
        obs = pd.DataFrame({'donor': 'sim', 'group': 'case'}, index=a.obs_names.astype(str))
        return dict(
            X=sp.csr_matrix(a.X).astype(np.float32),
            is_log=False,
            features=a.var_names.astype(str).to_numpy(),
            kind='gene',
            obs=obs,
            species='human',
            ppi_files=PPI['human'],
            truth_file=str(sim_dir / f'sim_{seed}_truth.tsv'),
        )

    d = sim_dir / f'sim_{seed}_PPI_associated'
    counts = pd.read_csv(require_file(d / 'Observed_Counts.tsv', 'sim'), sep='\t', index_col=0)
    panel_path = sim_dir / 'panel.tsv'
    genes = pd.read_csv(panel_path, sep='\t')['gene'].astype(str).to_numpy() if panel_path.exists() else counts.index.astype(str).to_numpy()
    obs = pd.DataFrame({'donor': 'sim', 'group': 'case'}, index=counts.columns.astype(str))
    return dict(
        X=sp.csr_matrix(counts.to_numpy(np.float32).T),
        is_log=False,
        features=genes,
        kind='gene',
        obs=obs,
        species='human',
        ppi_files=PPI['human'],
        truth_file=str(d / 'HIDDEN_Gene_Truth.tsv'),
    )
