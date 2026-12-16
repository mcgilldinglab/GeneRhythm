"""Longitudinal human COVID-19 (GSE173590) vs. healthy control (GSE190992) PBMC CD14+ monocytes (Figures 4 and 6).

Loads standardized ``.h5ad`` files from ``$GENERHYTHM_DATA/covid19_monocytes/``
(``covid19_monocytes.h5ad`` and optional full-PBMC ``pbmc_all.h5ad`` for HVG selection),
or reads raw per-sample GEO ``.h5`` downloads when placed under ``$GENERHYTHM_DATA/covid19_monocytes/raw/``.
"""
import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

_text = lambda a: np.array([v.decode() if isinstance(v, bytes) else str(v) for v in a])


def load():
    base = DATA / 'covid19_monocytes'
    h5ad_path = base / 'covid19_monocytes.h5ad'
    if h5ad_path.exists():
        a = ad.read_h5ad(h5ad_path)
        obs = pd.DataFrame(
            {
                'donor': a.obs['donor'].astype(str).to_numpy(),
                'group': a.obs['group'].astype(str).to_numpy(),
                'time': a.obs['time'].to_numpy(float),
            },
            index=a.obs_names.astype(str),
        )
        all_path = base / 'pbmc_all.h5ad'
        X_hvg = sp.csr_matrix(ad.read_h5ad(all_path).X).astype(np.float32) if all_path.exists() else sp.csr_matrix(a.X).astype(np.float32)
        return dict(
            X=sp.csr_matrix(a.X).astype(np.float32),
            X_hvg=X_hvg,
            is_log=bool(a.uns.get('is_log', False)),
            features=a.var_names.astype(str).to_numpy(),
            kind='gene',
            obs=obs,
            species='human',
            ppi_files=PPI['human'],
            endpoint='high_power',
        )

    raw = require_file(base / 'raw/meta/GSE173590_rna_samples.tsv', 'allen_covid').parents[1]
    cov = pd.read_csv(raw / 'meta/GSE173590_rna_samples.tsv', sep='\t')
    cov = cov[(cov.disease == 'COVID-19') & cov.url.str.endswith('labeled.h5')].copy()
    cov['individual'] = 'COVID_' + cov.patient_id.astype(str)
    cov['day'] = cov.days_symptom_onset.astype(float)
    cov['file'] = 'GSE173590/' + cov.url.str.split('/').str[-1]
    cov['condition'] = 'COVID'

    hea = pd.read_csv(raw / 'meta/GSE190992_samples.tsv', sep='\t')
    hea = hea[(hea.strategy == 'RNA-Seq') & hea.title.str.startswith('PTID')].copy()
    parts = hea.title.str.extract(r'^(PTID\d+)_W(\d+)_')
    hea['individual'] = 'Healthy_' + parts[0]
    hea['day'] = parts[1].astype(float) * 7.0
    hea['file'] = 'GSE190992/' + hea.url.str.split('/').str[-1]
    hea['condition'] = 'Healthy'

    samples = pd.concat([cov[['gsm', 'individual', 'condition', 'day', 'file']], hea[['gsm', 'individual', 'condition', 'day', 'file']]]).sort_values(['condition', 'individual', 'day']).reset_index(drop=True)
    blocks, hvg_blocks, obs_list, names = [], [], [], None
    for row in samples.itertuples():
        with h5py.File(raw / row.file, 'r') as f:
            g = f['matrix']
            shape = tuple(int(v) for v in g['shape'][:])
            x = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=shape)
            fname, ftype = _text(g['features/name'][:]), _text(g['features/feature_type'][:])
            label = _text(g['observations/seurat_pbmc_type'][:])
        gene = ftype == 'Gene Expression'
        names = fname[gene] if names is None else names
        x = x[np.flatnonzero(gene)]
        total = np.asarray(x.sum(0)).ravel()
        allc = np.flatnonzero(total > 0)
        keep = np.flatnonzero((label == 'CD14+ Monocytes') & (total > 0))
        blocks.append(x[:, keep].T.tocsr())
        hvg_blocks.append(x[:, allc].T.tocsr())
        obs_list.append(
            pd.DataFrame(
                {'donor': row.individual, 'group': 'case' if row.condition == 'COVID' else 'control', 'time': row.day, 'gsm': row.gsm},
                index=[f'{row.gsm}_{i}' for i in keep],
            )
        )
    return dict(
        X=sp.vstack(blocks, format='csr'),
        X_hvg=sp.vstack(hvg_blocks, format='csr'),
        is_log=False,
        features=names,
        kind='gene',
        obs=pd.concat(obs_list),
        species='human',
        ppi_files=PPI['human'],
        endpoint='high_power',
    )


def families(names):
    return {'gene': ([[i] for i in range(len(names))], list(names), True)}
