"""LIBD human dorsolateral prefrontal cortex 10x Visium section 151673 (Figure 5A-5F).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/spatial_libd_151673/libd_151673.h5ad``
(download and build via ``python -m datasets.prepare --dataset spatial_libd --download``).
"""
import json
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

DEFAULT_PATHS = {
    'Cross': {'start': [9392.0, 4687.0], 'end': [3351.7, 4687.0]},
    'Intra': {'start': [9392.0, 4687.0], 'end': [9392.0, 6064.8]},
}


def load():
    path = require_file(DATA / 'spatial_libd_151673/libd_151673.h5ad', 'spatial_libd')
    a = ad.read_h5ad(path)
    layer = a.obs['layer'].astype(str).to_numpy()
    xy = np.column_stack([a.obs['x'].to_numpy(float), a.obs['y'].to_numpy(float)])
    obs = pd.DataFrame(
        {'x': xy[:, 0], 'y': xy[:, 1], 'layer': layer},
        index=a.obs_names.astype(str),
    )
    paths = a.uns.get('paths', DEFAULT_PATHS)
    elig_cross = np.arange(len(obs))
    elig_intra = np.flatnonzero(layer == 'WM')
    lines = {
        'case': (np.array(paths['Cross']['start'], float), np.array(paths['Cross']['end'], float), elig_cross),
        'control': (np.array(paths['Intra']['start'], float), np.array(paths['Intra']['end'], float), elig_intra),
    }

    hires_image, hires_scale = None, 1.0
    sp_uns = a.uns.get('spatial', {})
    if sp_uns:
        lib = next(iter(sp_uns.values()))
        hires_image = lib.get('images', {}).get('hires')
        hires_scale = float(lib.get('scalefactors', {}).get('tissue_hires_scalef', 1.0))
    if hires_image is None:
        for sub in ('spatial', 'raw', ''):
            img_p = path.parent / sub / 'tissue_hires_image.png'
            sf_p = path.parent / sub / 'scalefactors_json.json'
            if img_p.exists():
                hires_image = img_p
                if sf_p.exists():
                    hires_scale = float(json.loads(sf_p.read_text()).get('tissue_hires_scalef', 1.0))
                break

    return dict(
        X=sp.csr_matrix(a.X).astype(np.float32),
        is_log=False,
        features=a.var_names.astype(str).to_numpy(),
        kind='gene',
        obs=obs,
        xy=xy,
        layers=layer,
        paths=paths,
        eligible={'Cross': elig_cross, 'Intra': elig_intra},
        lines=lines,
        hires_image=hires_image,
        hires_scale=hires_scale,
        species='human',
        ppi_files=PPI['human'],
        endpoint='full_power',
    )
