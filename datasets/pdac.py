"""Human pancreatic ductal adenocarcinoma scRNA-seq (Peng et al., GSA PRJCA001063; Figure 6).

Reads standardized ``.h5ad`` from ``$GENERHYTHM_DATA/pdac/PDAC_PRJCA001063.h5ad`` (ductal types 1 & 2
comparing tumor vs. normal ductal cells) together with CMAP drug-target and pathway catalogs under
``$GENERHYTHM_DATA/pdac/``.
"""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import DATA, PPI, require_file

PDAC_DIR = DATA / 'pdac'
CMAP = PDAC_DIR / 'cmap_drug_target_genes.npy'
FDA_EVIDENCE = PDAC_DIR / 'FDA_PDAC_Evidence.tsv'
H5AD_FILE = PDAC_DIR / 'PDAC_PRJCA001063.h5ad'
PATHWAYS = PDAC_DIR / 'Pathway_Catalog.tsv'


def cmap_targets():
    raw = np.load(require_file(CMAP, 'pdac'), allow_pickle=True).item()
    return {term: {str(v).partition(':')[0].strip().upper() for v in vals} for term, vals in raw.items()}


def fda_targets():
    if not FDA_EVIDENCE.exists():
        return []
    ev = pd.read_csv(FDA_EVIDENCE, sep='\t')
    targets = cmap_targets()
    drugs = sorted(ev.loc[ev.represented_in_CMap, 'term'])
    return sorted(set().union(*(targets[d] for d in drugs if d in targets)))


def load():
    a = ad.read_h5ad(require_file(H5AD_FILE, 'pdac'))
    Xa = sp.csr_matrix(a.X).astype(np.float32)
    names = np.char.upper(a.var_names.astype(str).to_numpy())
    if 'Cell_type' in a.obs:
        sel = a.obs['Cell_type'].astype(str).isin(['Ductal cell type 1', 'Ductal cell type 2']).to_numpy()
    else:
        sel = np.ones(a.n_obs, dtype=bool)
    meta = a.obs.iloc[sel].reset_index(drop=False)
    donor_col = 'Patient' if 'Patient' in meta else 'donor'
    if 'group' in meta:
        grp = meta['group'].astype(str).to_numpy()
    else:
        grp = np.where(meta['Type'].astype(str).eq('T'), 'case', 'control')
    idx = meta['CELL'].astype(str) if 'CELL' in meta else a.obs_names[sel].astype(str)
    obs = pd.DataFrame({'donor': meta[donor_col].astype(str).to_numpy(), 'group': grp}, index=idx)
    return dict(
        null_seed=20261122,
        donor_key=lambda v: (v[0], int(v[1:])) if len(v) > 1 and v[1:].isdigit() else (v, 0),
        X=Xa[sel].tocsr(),
        X_hvg=Xa,
        is_log=True,
        features=names,
        kind='gene',
        obs=obs,
        species='human',
        ppi_files=PPI['human'],
        extra_model_features=fda_targets(),
    )


def families(names):
    gi = {g: i for i, g in enumerate(names)}
    out = {'gene': ([[i] for i in range(len(names))], list(names), True)}
    if CMAP.exists():
        drugs = [(t, sorted(gi[x] for x in tg)) for t, tg in cmap_targets().items() if tg and all(x in gi for x in tg)]
        out['drug'] = ([d[1] for d in drugs], [d[0] for d in drugs], False)
    if PATHWAYS.exists():
        cat = pd.read_csv(PATHWAYS, sep='\t', keep_default_na=False)
        pw = []
        for r in cat.itertuples():
            members = sorted({gi[x] for x in (r.mapped_genes + ';' + r.missing_genes).split(';') if x in gi})
            if len(members) >= 5:
                pw.append((r.term, members))
        out['pathway'] = ([p[1] for p in pw], [p[0] for p in pw], False)
    return out
