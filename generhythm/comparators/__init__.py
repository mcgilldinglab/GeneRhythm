"""Fig. 3 comparator methods on a clustering unit, one procedure for every dataset.

union of the 2026-12-13 runners `run_fig3_modular_kr.py` (nasal), `09b_run_fig3_modular.py` (T1D, T2D),
`03_run_blood_baselines.py` (neural) and `06_run_native_scstem_pseudo.py` (scSTEM of T2D / neural). Those runners differ
only in how the unit's files are found and in the scNET species. Their method calls and arguments are identical:

  rhythm   rhythm_prepare_parallel.R on observed.csv (K 10, periods 0.5-1, seed 11): JTK_CYCLE, MetaCycle and Oscope,
           each clustered by default Leiden on its own features (rhythm_leiden)
  scstem   native scSTEM: run_scstem_monocle.R (its own Monocle3, use_partition = TRUE, largest partition) on the unit's analysed
           cells (scstem_in/), then scSTEM.jar for the 10 seeds
  seed     WGCNA (wgcna_seedable.R) and scNET (150 epochs; human = gene symbols, mouse = aliases) for one seed
  score    CH and DB on the gene-wise z-scored observed points, co-expression Z (1000 permutations, 50,000 pairs, seed 0);
           the same metrics as generhythm.clustering.evaluate

Unit folder: inputs.npz (genes, matrix = observed points, coord_0), aliases.tsv, observed.csv and scstem_in/ (written by
`pipelines.comparator_inputs`).
"""
import importlib
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

REF = Path(__file__).resolve().parent / 'ref'
EXTERNAL = Path(os.environ.get('GENERHYTHM_EXTERNAL', './external'))   # scSTEM.jar + settings template, scNET Data
SEEDS = [11, 17, 23, 31, 47, 71, 101, 131, 197, 271]
RHYTHM_METHODS = ['JTK_CYCLE', 'MetaCycle', 'Oscope']


def _import_ref():
    if str(REF) not in sys.path:
        sys.path.insert(0, str(REF))
    if 'pkg_resources' not in sys.modules:   # scNET imports pkg_resources.resource_filename (same shim as the runners)
        _pr = types.ModuleType('pkg_resources')
        _pr.resource_filename = lambda pkg, res: str(Path(importlib.import_module(pkg).__file__).resolve().parent / res)
        sys.modules['pkg_resources'] = _pr
    import clustering_baselines, rhythm_leiden, benchmarking
    return clustering_baselines, rhythm_leiden, benchmarking


def write_unit_files(udir, X_cells, cell_ids, monocle_inputs=None):
    """observed.csv (genes x points, columns = rescaled coordinate, '%.6f') and scstem_in/ (the unit's analysed cells).
    monocle_inputs: a Monocle3 input folder of the same cells (pseudotime units), linked instead of rewritten."""
    udir = Path(udir); a = np.load(udir / 'inputs.npz', allow_pickle=True)
    genes = a['genes'].astype(str)
    obs = pd.DataFrame(a['matrix'], index=genes, columns=[f'{v:.6f}' for v in a['coord_0']]); obs.index.name = 'gene'
    obs.to_csv(udir / 'observed.csv')
    sc_in = udir / 'scstem_in'; sc_in.mkdir(exist_ok=True)
    if monocle_inputs is not None:
        for fn in ('pooled.mtx', 'cells.csv', 'genes.csv'):
            if not (sc_in / fn).exists():
                (sc_in / fn).symlink_to(Path(monocle_inputs) / fn)
    else:
        sio.mmwrite(str(sc_in / 'pooled.mtx'), X_cells.T.tocsr().astype(np.float32))
        pd.DataFrame({'gene_id': genes}).to_csv(sc_in / 'genes.csv', index=False)
        pd.DataFrame({'cell_id': cell_ids, 'time_point': 0}).to_csv(sc_in / 'cells.csv', index=False)


def _unit(udir):
    a = np.load(Path(udir) / 'inputs.npz', allow_pickle=True)
    genes = a['genes'].astype(str); xe = a['matrix'].astype(float)
    al = Path(udir) / 'aliases.tsv'   # scNET names for mouse (symbol, or the ID where the symbol is duplicated)
    aliases = pd.read_csv(al, sep='\t').alias.astype(str).to_numpy() if al.exists() else genes
    return genes, aliases, xe


def rhythm(udir):
    _, RL, _ = _import_ref()
    B = Path(udir) / 'baselines'; rc = B / 'rhythm_cache'; out = B / 'rhythm_leiden'; rc.mkdir(parents=True, exist_ok=True); out.mkdir(exist_ok=True)
    if not (rc / 'OFFICIAL_METHOD_ADAPTERS_COMPLETE').exists():
        env = {**os.environ, 'GR_RHYTHM_CORES': os.environ.get('SLURM_CPUS_PER_TASK', '4')}
        subprocess.run(['Rscript', str(REF / 'rhythm_prepare_parallel.R'), str(Path(udir) / 'observed.csv'), str(rc), '10', '.5', '1', '11'],
                       check=True, env=env)
    if not (out / 'rhythm_leiden_labels.csv').exists():
        RL.rhythm_leiden(rc, out)


def scstem(udir):
    CB, _, _ = _import_ref()
    W = Path(udir) / 'scstem_in'; pt = W / 'scstem_pseudotime_matrix.tsv'
    if not pt.exists():
        # scSTEM's own Monocle3 run: one BLAS / OpenMP thread, as every Monocle3 run (2026-12-14)
        subprocess.run(['Rscript', str(REF / 'run_scstem_monocle.R'), str(W)], check=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
    m = pd.read_csv(pt, sep='\t'); g_pt = m['gene'].astype(str).to_numpy(); x_pt = m.iloc[:, 1:].to_numpy(float)
    out = Path(udir) / 'baselines/scstem_out'; out.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        os.environ['GR_REPEAT_SEED'] = str(seed)
        sd = out / f'seed_{seed}'; sd.mkdir(exist_ok=True)
        if not (sd / 'assignments.tsv').exists():
            try:
                got = CB.run_scstem(x_pt, g_pt, sd, stem_jar=EXTERNAL / 'scSTEM-STEM-java/scSTEM.jar',
                                    settings_template=EXTERNAL / 'scSTEM-STEM-java/stem_setting_template', random_seed=seed)
                lab = got.labels
            except RuntimeError:
                # native STEM gene filter removed every gene ("All Genes Filtered"): scSTEM assigns no gene -> all unassigned
                txt = ''.join((sd / f).read_text() for f in ('native_stdout.txt', 'native_stderr.txt') if (sd / f).exists())
                if 'All Genes Filtered' not in txt:
                    raise
                lab = np.array(['unassigned'] * len(g_pt))
                (sd / 'ALL_GENES_FILTERED_BY_SCSTEM').write_text('native STEM filter removed all genes; scored as all unassigned\n')
            pd.DataFrame({'gene': g_pt, 'cluster': lab}).to_csv(sd / 'assignments.tsv', sep='\t', index=False)


def seed(udir, seed_i, species):
    CB, _, _ = _import_ref()
    genes, aliases, xe = _unit(udir); s = SEEDS[seed_i]; os.environ['GR_REPEAT_SEED'] = str(s)
    sdir = Path(udir) / f'baselines/seed_{s}'; sdir.mkdir(parents=True, exist_ok=True)
    if (sdir / 'COMPLETE').exists():
        return
    wf = sdir / 'WGCNA'; wf.mkdir(exist_ok=True)
    if not (wf / 'assignments.tsv').exists():
        got = CB.run_wgcna(xe, genes, wf, r_script=REF / 'wgcna_seedable.R')
        pd.DataFrame({'gene': genes, 'cluster': got.labels}).to_csv(wf / 'assignments.tsv', sep='\t', index=False)
    sf = sdir / 'scNET'; sf.mkdir(exist_ok=True)
    if not (sf / 'assignments.tsv').exists():
        pkg = sf / 'package/scNET'; pkg.mkdir(parents=True, exist_ok=True)
        for p in (REF / 'scNET_seedable/scNET').glob('*.py'):
            shutil.copy2(p, pkg / p.name)
        for sub in ['Embedding', 'Models', 'KNNs']:
            (pkg / sub).mkdir(exist_ok=True)
        if not (pkg / 'Data').exists():
            (pkg / 'Data').symlink_to(EXTERNAL / 'scNET/scNET/Data', target_is_directory=True)
        sys.path.insert(0, str(pkg.parent))
        got = CB.run_scnet(xe, genes if species == 'human' else aliases, sf, species=species, max_epoch=150,
                           project_name=f'rr_{Path(udir).name}_{s}')
        pd.DataFrame({'gene': genes, 'cluster': got.labels}).to_csv(sf / 'assignments.tsv', sep='\t', index=False)
    w = pd.read_csv(wf / 'assignments.tsv', sep='\t').set_index('gene').loc[genes, 'cluster'].to_numpy(str)
    n = pd.read_csv(sf / 'assignments.tsv', sep='\t').set_index('gene').loc[genes, 'cluster'].to_numpy(str)
    pd.DataFrame({'gene': genes, 'WGCNA': w, 'scNET': n}).to_csv(sdir / 'assignments.tsv', sep='\t', index=False)
    (sdir / 'COMPLETE').write_text('passed\n')


def _canonical(labels):
    return np.array([f'c{i:04d}' for i in pd.factorize(np.asarray(labels).astype(str), sort=False)[0]])


def _score_one(args):
    xe, ze, lab = args
    _, _, BM = _import_ref()
    k = len(set(lab)); ok = 1 < k < len(lab)
    ch = float(calinski_harabasz_score(ze, lab)) if ok else np.nan
    db = float(davies_bouldin_score(ze, lab)) if ok else np.nan
    co = float(BM.evaluate_feature_coherence(xe, _canonical(lab), permutations=1000, max_pairs=50000, seed=0)
               .global_metrics['median_coherence_z']) if ok else np.nan
    return ch, db, co, k


def score(udir, workers=8):
    from concurrent.futures import ProcessPoolExecutor
    genes, _, xe = _unit(udir); B = Path(udir) / 'baselines'
    ze = (xe - xe.mean(axis=1, keepdims=True)) / np.maximum(xe.std(axis=1, keepdims=True), 1e-12)
    rl = pd.read_csv(B / 'rhythm_leiden/rhythm_leiden_labels.csv').astype({'feature': str}).set_index('feature').loc[genes]
    tags, labs = [], []
    for m in RHYTHM_METHODS:
        tags.append(('rhy', m)); labs.append(rl[m].fillna('unassigned').astype(str).to_numpy())
    for s in SEEDS:
        tab = pd.read_csv(B / f'seed_{s}/assignments.tsv', sep='\t').fillna('unassigned').set_index('gene').loc[genes]
        st = pd.read_csv(B / f'scstem_out/seed_{s}/assignments.tsv', sep='\t').fillna('unassigned').set_index('gene').reindex(genes).fillna('unassigned')
        for m, lab in (('WGCNA', tab['WGCNA']), ('scNET', tab['scNET']), ('scSTEM', st.iloc[:, 0])):
            tags.append((s, m)); labs.append(lab.astype(str).to_numpy())
    with ProcessPoolExecutor(workers) as ex:
        res = dict(zip(tags, ex.map(_score_one, [(xe, ze, l) for l in labs])))
    rows = []
    for s in SEEDS:
        for m in ['WGCNA', 'scNET', 'scSTEM'] + RHYTHM_METHODS:
            ch, db, co, k = res[(s, m) if m not in RHYTHM_METHODS else ('rhy', m)]
            for metric, val in (('CH_z', ch), ('DB_z', db), ('coexpression_z', co)):
                rows.append(dict(unit=Path(udir).name, seed=s, method=m, metric=metric, value=val, n_clusters=k))
    df = pd.DataFrame(rows); df.to_csv(B / 'baselines_scores.tsv', sep='\t', index=False)
    (B / 'BASELINES_COMPLETE').write_text('passed\n')
    return df
