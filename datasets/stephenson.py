"""External COVID-19 PBMC CD14+ monocyte validation (Stephenson et al., ArrayExpress E-MTAB-10026; Figure S9).

Reads the public ``.h5ad`` from ``$GENERHYTHM_DATA/covid19_stephenson/covid_portal_210320_with_raw.h5ad``
alongside the healthy monocyte controls from ``$GENERHYTHM_DATA/covid19_monocytes/``.
"""
import os
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file


def _lognorm(X: sp.csr_matrix) -> sp.csr_matrix:
    lib = np.asarray(X.sum(1)).ravel().astype(np.float64)
    y = sp.diags((1e4 / np.maximum(lib, 1.0)).astype(np.float32)) @ X.astype(np.float32)
    y = y.tocsr()
    y.data = np.log1p(y.data)
    return y


def load():
    src = require_file(DATA / 'covid19_stephenson/covid_portal_210320_with_raw.h5ad', 'stephenson')
    feat_env = os.environ.get('GENERHYTHM_COVID_FEATURES') or os.environ.get('GR_ALLEN_F4_FEATURES')
    feat_file = require_file(Path(feat_env) if feat_env else (DATA / 'covid19_monocytes/features.tsv'), 'allen_covid')
    feats = pd.read_csv(feat_file, sep='\t').iloc[:, 0].astype(str).to_numpy()

    a = ad.read_h5ad(src, backed='r')
    obs = a.obs[['Status', 'Resample', 'Collection_Day', 'initial_clustering', 'patient_id', 'Days_from_onset']].copy()
    var = a.var[['feature_types']].copy()
    a.file.close()

    day = pd.to_numeric(obs.Days_from_onset.astype(str), errors='coerce')
    keep = (
        obs.Status.astype(str).eq('Covid')
        & obs.Resample.astype(str).eq('Initial')
        & obs.Collection_Day.astype(str).eq('D0')
        & obs.initial_clustering.astype(str).eq('CD14')
        & day.notna()
    )
    rows = np.flatnonzero(keep.to_numpy())
    gex = np.flatnonzero(var.feature_types.astype(str).eq('Gene Expression').to_numpy())
    sym = var.index.astype(str).to_numpy()[gex]

    blocks = []
    with h5py.File(src, 'r') as f:
        g = f['layers/raw']
        ip = g['indptr'][:].astype(np.int64)
        n = len(obs)
        for b0 in range(0, n, 20000):
            b1 = min(n, b0 + 20000)
            sel = rows[(rows >= b0) & (rows < b1)] - b0
            if not len(sel):
                continue
            x = sp.csr_matrix((g['data'][ip[b0]:ip[b1]], g['indices'][ip[b0]:ip[b1]], ip[b0:b1 + 1] - ip[b0]), shape=(b1 - b0, len(var)))
            blocks.append(x[sel][:, gex].tocsr())
    Xc = sp.vstack(blocks, format='csr')
    Xc.sum_duplicates()
    ok = np.asarray(Xc.sum(1)).ravel() > 0
    Xc, rows = Xc[ok], rows[ok]
    o = obs.iloc[rows]
    pos = pd.Series(np.arange(len(sym)), index=sym)
    pos = pos[~pos.index.duplicated()]
    use = feats[np.isin(feats, pos.index)]
    Lc = _lognorm(Xc)[:, pos.loc[use].to_numpy()]
    oc = pd.DataFrame(
        {'donor': 'COVID_' + o.patient_id.astype(str).to_numpy(), 'group': 'case', 'time': day.iloc[rows].to_numpy(float), 'source': 'Stephenson'},
        index='S_' + o.index.astype(str),
    )

    from . import allen_covid
    disc = allen_covid.load()
    ctl_mask = disc['obs']['group'].eq('control').to_numpy()
    hp = pd.Series(np.arange(len(disc['features'])), index=disc['features'])
    hp = hp[~hp.index.duplicated()]
    Lh = disc['X'][ctl_mask] if disc['is_log'] else _lognorm(disc['X'][ctl_mask])
    Lh = Lh[:, hp.loc[use].to_numpy()]
    oh = disc['obs'].loc[ctl_mask, ['donor', 'group', 'time']].copy()
    oh['source'] = 'Healthy_GSE190992'

    D = dict(
        X=sp.vstack([Lc, Lh], format='csr'),
        is_log=True,
        features=use,
        kind='gene',
        obs=pd.concat([oc, oh]),
        species='human',
        ppi_files=PPI['human'],
        endpoint='high_power',
    )
    D['_sel'] = np.arange(len(use))
    D['_qc'] = dict(rule='discovery HVGs present in external cohort', discovery_hvgs=len(feats), present=len(use))
    return D
