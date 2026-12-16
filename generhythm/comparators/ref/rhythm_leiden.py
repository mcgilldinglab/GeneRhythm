"""Rhythm comparators clustered with Scanpy's default Leiden instead of k-means / PAM with a K
borrowed from a GeneRhythm model. Inputs are the unchanged official adapter caches of rhythm_prepare_parallel.R:
  JTK_CYCLE  jtk_cycle_adapter_features.csv  -> robust column standardisation (median / MAD, as rhythm_recluster.R) -> default Leiden
  MetaCycle  metacycle_adapter_features.csv  -> same
  Oscope     oscope_distance.csv.gz           -> default 15-nearest-neighbour graph on the precomputed Oscope sine distance -> default Leiden
Default Leiden = sc.pp.neighbors (15 neighbours) + sc.tl.leiden (resolution 1, random_state 0): no cluster count is supplied,
exactly as for GeneRhythm (benchmarking.leiden_default_clustering). Deterministic, so the labels do not depend on the model seed."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def standardize_columns(x):
    x = np.asarray(x, float).copy()
    for j in range(x.shape[1]):
        col = x[:, j]; ok = np.isfinite(col)
        if not ok.any():
            x[:, j] = 0; continue
        center = np.median(col[ok]); spread = np.median(np.abs(col[ok] - center))
        if not np.isfinite(spread) or spread < 1e-12:
            spread = np.std(col[ok], ddof=1) if ok.sum() > 1 else np.nan
        if not np.isfinite(spread) or spread < 1e-12:
            spread = 1.0
        x[:, j] = (col - center) / spread
    x[~np.isfinite(x)] = 0
    return x


def _leiden(adata):
    import scanpy as sc
    sc.tl.leiden(adata)
    return adata.obs['leiden'].astype('category').cat.codes.to_numpy(int)


def leiden_features(x):
    import anndata as ad, scanpy as sc
    a = ad.AnnData(X=standardize_columns(x).astype(np.float32)); sc.pp.neighbors(a)
    return _leiden(a)


def leiden_distance(d):
    import anndata as ad, scanpy as sc
    d = np.asarray(d, float); assert d.shape[0] == d.shape[1] and np.isfinite(d).all()
    a = ad.AnnData(X=np.zeros((d.shape[0], 1), np.float32)); a.obsm['D'] = d.astype(np.float32)
    sc.pp.neighbors(a, use_rep='D', metric='precomputed')
    return _leiden(a)


def rhythm_leiden(cache, out=None):
    cache = Path(cache)
    jtk = pd.read_csv(cache / 'jtk_cycle_adapter_features.csv'); meta = pd.read_csv(cache / 'metacycle_adapter_features.csv')
    assert (jtk.iloc[:, 0].astype(str).to_numpy() == meta.iloc[:, 0].astype(str).to_numpy()).all()
    feat = jtk.iloc[:, 0].astype(str).to_numpy()
    if (cache / 'JTK_RESOURCE_NA.json').exists():
        assert jtk.iloc[:, 1:].isna().all().all(); jl = np.array(['unassigned'] * len(feat))
    else:
        jl = leiden_features(jtk.iloc[:, 1:].to_numpy()).astype(str)
    ml = leiden_features(meta.iloc[:, 1:].to_numpy()).astype(str)
    dist = pd.read_csv(cache / 'oscope_distance.csv.gz').to_numpy(float); assert dist.shape == (len(feat), len(feat))
    ol = leiden_distance(dist).astype(str)
    t = pd.DataFrame({'feature': feat, 'JTK_CYCLE': jl, 'MetaCycle': ml, 'Oscope': ol})
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True); t.to_csv(out / 'rhythm_leiden_labels.csv', index=False)
        (out / 'info.json').write_text(json.dumps(dict(cache=str(cache), rule='scanpy default Leiden, no K', n_clusters={m: int(len(set(t[m]))) for m in ['JTK_CYCLE', 'MetaCycle', 'Oscope']}), indent=1))
    return t
