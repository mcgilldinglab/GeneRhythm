"""One pipeline per task type. A dataset enters only through an adapter (generhythm/datasets/*.py) that loads data and names
groups; no pipeline step reads a dataset name. Every step comes from the modules above (preprocessing, points, drg, model_inputs,
model, clustering, perturbation, enrichment).

Adapter contract (`load()` returns a dict):
  X          cells x ALL features: raw counts (is_log False) or log1p(1e4 x count / total) (is_log True)
  features   feature names; kind 'gene' | 'peak' (peaks also need `chroms`)
  obs        DataFrame, one row per cell, columns used by the task:
               group     'case' / 'control'
               donor     individual (pseudotime: path choice is per donor; one sample per group -> the group)
               time      sampling time (real time)
               x, y, line_eligible_<line>   (spatial)
  species    'human' | 'mouse' (PPI database);  endpoint   DRG endpoint (spec row "Endpoints")
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import drg, points as PT, model_inputs as MI, model as M, clustering as CL, perturbation as PB
from .preprocessing import normalize_log1p, select_features


def _log(D):
    return sp.csr_matrix(D['X']).astype(np.float32) if D.get('is_log') else normalize_log1p(D['X'])


def _write(out, name, obj):
    Path(out).mkdir(parents=True, exist_ok=True)
    if isinstance(obj, pd.DataFrame):
        obj.to_csv(Path(out) / name, sep='\t', index=False)
    else:
        (Path(out) / name).write_text(json.dumps(obj, indent=1, default=str))


def features_for(D, cells=None):
    """Feature filter + HVG call on ALL cells of the dataset file (D['X_hvg'], every cell type, individual, time and group; user
    computed over all cells of the dataset), normalized per cell over all features; returns the analyzed cells' log1p matrix
    restricted to the selected features. `cells` is accepted for older callers and ignored."""
    if '_sel' not in D:
        Xh = D.get('X_hvg', D['X'])
        XLh = sp.csr_matrix(Xh).astype(np.float32) if D.get('is_log') else normalize_log1p(Xh)
        sel, qc = select_features(XLh, D['features'], np.arange(XLh.shape[0]), kind=D.get('kind', 'gene'), chroms=D.get('chroms'),
                                  qc_names=D.get('qc_names'))
        qc['hvg_cells'] = int(XLh.shape[0]); qc['analysed_cells'] = int(D['X'].shape[0])
        D['_sel'], D['_qc'] = sel, qc
        D.pop('X_hvg', None); del XLh
        if D.get('qc_names') is not None:
            D['aliases'] = PT.unique_aliases(np.asarray(D['qc_names'])[sel], np.asarray(D['features'])[sel])
    sel = D['_sel']
    return _log(D)[:, sel].tocsr(), np.asarray(D['features'])[sel], D['_qc']


def _drg_tables(X, names, comparisons, endpoint, out):
    """main / nc_case / nc_ctl RankSwap tests, Wilcoxon on the main test's cells, frequency-only list."""
    res = {}
    for cname, groups in comparisons.items():
        tb, rs, red = drg.run(X, names, groups)
        _write(out, f'per_feature__{cname}.tsv', tb)
        res[cname] = dict(cells=rs.n, points=rs.K, redraws=red, testable=int(tb[endpoint + '__p'].notna().sum()),
                          significant=int((tb[endpoint + '__bh'] < .05).sum()))
        if cname == 'main':
            ca_, ct_ = np.unique(rs.rows[rs.grp]), np.unique(rs.rows[~rs.grp])
            if np.isin(ca_, ct_).any():      # spatial windows: a spot may sit on both lines -> it enters both groups (01_spatial_keepribo.py)
                de_rows = np.r_[ca_, ct_]; is_case = np.r_[np.ones(len(ca_), bool), np.zeros(len(ct_), bool)]
            else:
                de_rows = np.unique(rs.rows); is_case = np.isin(de_rows, rs.rows[rs.grp])
            de = drg.wilcoxon(X, names, de_rows, is_case); _write(out, 'DE_wilcoxon.tsv', de)
            only, D_, E_ = drg.frequency_only(tb, endpoint, de)
            _write(out, 'frequency_only.tsv', pd.DataFrame({'feature': only}))
            res['main'].update(DE=len(E_), overlap=len(D_ & E_), frequency_only=len(only))
    _write(out, 'Summary.json', dict(endpoint=endpoint, **res))
    return res


# =============================================================================================== DRG: pseudotime
def drg_pseudotime(D, out, workdir, trajectory_from=None):
    """Monocle3 per group (case, control, random halves of each), per-donor most-cells path, pooled pieces, RankSwap.
    trajectory_from: a finished workdir whose trajectories are reused (multiome: peaks use the RNA trajectories)."""
    obs = D['obs']; cells = np.arange(len(obs))
    X, names, qc = features_for(D, cells)
    ids = obs.index.astype(str).to_numpy(); row_of = pd.Series(np.arange(len(obs)), index=ids)
    donor = obs.donor.astype(str).to_numpy()
    grp = {'case': np.flatnonzero(obs.group.eq('case').to_numpy()), 'control': np.flatnonzero(obs.group.eq('control').to_numpy())}
    halves = PT.random_halves([('ctl', grp['control']), ('case', grp['case'])])
    sets = {'case': grp['case'], 'control': grp['control'], 'caseA': halves['case'][0], 'caseB': halves['case'][1],
            'ctlA': halves['ctl'][0], 'ctlB': halves['ctl'][1]}
    task = Path(trajectory_from or workdir)
    if trajectory_from is None:
        for g, r in sets.items():
            PT.write_monocle_inputs(task, g, X[r], ids[r], names)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(lambda g: PT.run_monocle(task, g), sets))
    load = lambda g: PT.pseudotime_group(task / f'groups/{g}/trajectory', row_of, donor, D.get('donor_key'))[0]
    comps = {'main': ('case', 'control'), 'nc_case': ('caseA', 'caseB'), 'nc_ctl': ('ctlA', 'ctlB')}
    comparisons = {c: PT.pooled_pieces([load(a), load(b)]) for c, (a, b) in comps.items()}
    _write(out, 'features.tsv', pd.DataFrame({'feature': names})); _write(out, 'feature_qc.json', qc)
    return _drg_tables(X, names, comparisons, D['endpoint'], out)


# =============================================================================================== DRG: real time
def realtime_cells(obs):
    """Cells entering a pooled real-time comparison: per group, sampling times observed in >= 2 individuals."""
    keep = np.zeros(len(obs), bool)
    for g in ('case', 'control'):
        m = obs.group.eq(g).to_numpy()
        ok = PT.times_in_two_individuals(obs.time.to_numpy(float)[m], obs.donor.astype(str).to_numpy()[m])
        keep |= m & np.isin(obs.time.to_numpy(float), ok)
    return np.flatnonzero(keep)


def drg_realtime(D, out):
    obs = D['obs']; cells = realtime_cells(obs)
    X, names, qc = features_for(D, cells)
    t = obs.time.to_numpy(float); g_ = obs.group.to_numpy()
    case, ctl = cells[g_[cells] == 'case'], cells[g_[cells] == 'control']
    halves = PT.random_halves([('ctl', ctl), ('case', case)])
    grp = lambda r: PT.realtime_group(r, t[r])
    comparisons = {'main': [grp(case), grp(ctl)], 'nc_case': [grp(halves['case'][0]), grp(halves['case'][1])],
                   'nc_ctl': [grp(halves['ctl'][0]), grp(halves['ctl'][1])]}
    _write(out, 'features.tsv', pd.DataFrame({'feature': names})); _write(out, 'feature_qc.json', qc)
    return _drg_tables(X, names, comparisons, D['endpoint'], out)


# =============================================================================================== DRG: spatial
def drg_spatial(D, out):
    """lines = D['lines'] = {'case': (start, end, eligible spots), 'control': (...)} (Cross = case, Intra = control)."""
    xy = D['obs'][['x', 'y']].to_numpy(float); L = D['lines']
    win = lambda g, elig: PT.spatial_windows(L[g][0], L[g][1], xy, elig)
    main = [win('case', L['case'][2]), win('control', L['control'][2])]
    cells = np.unique(np.concatenate([m[0] for m in main]))
    X, names, qc = features_for(D, cells)
    halves = PT.random_halves([('ctl', L['control'][2]), ('case', L['case'][2])])
    comparisons = {'main': main, 'nc_ctl': [win('control', halves['ctl'][0]), win('control', halves['ctl'][1])],
                   'nc_case': [win('case', halves['case'][0]), win('case', halves['case'][1])]}
    _write(out, 'features.tsv', pd.DataFrame({'feature': names})); _write(out, 'feature_qc.json', qc)
    return _drg_tables(X, names, comparisons, D['endpoint'], out)


# =============================================================================================== model inputs
def profiles_pseudotime(D, X, names, workdir, groups=('all',)):
    """One Monocle3 graph per listed group (default: all cells as one group), per-donor path, pooled pieces -> one profile each."""
    obs = D['obs']; ids = obs.index.astype(str).to_numpy(); row_of = pd.Series(np.arange(len(obs)), index=ids)
    donor = obs.donor.astype(str).to_numpy(); task = Path(workdir); prof = []
    for g in groups:
        r = np.arange(len(obs)) if g == 'all' else np.flatnonzero(obs.group.eq(g).to_numpy())
        tdir = task / f'groups/{g}/trajectory'
        if not (tdir / 'cell_monocle.tsv').exists():
            PT.write_monocle_inputs(task, g, X[r], ids[r], names); PT.run_monocle(task, g)
        prof.append(PT.pseudotime_group(tdir, row_of, donor, D.get('donor_key'))[0])
    return PT.pooled_pieces(prof) if len(prof) == 2 else [PT.pooled_pieces([p])[0] for p in prof]


def ot_profile(X, shared_pca, labels, rows, t):
    """Viterbi maximum-probability path of per-time Leiden clusters linked by moscot TemporalProblem (05_nasal_keepribo_prep.py);
    returns (path-cluster rows, time index, times) for model_inputs."""
    import anndata as ad
    from moscot.problems.time import TemporalProblem
    from .core.ot_path import maximum_probability_path
    times = sorted(set(t[rows].tolist()))
    nodes_by_time, rows_nd, expr_nd, pca_nd = {}, [], [], []
    for tt in times:
        si = rows[t[rows] == tt]; nodes = []
        for cl in sorted(set(labels[si]), key=lambda v: int(v.rsplit('_C', 1)[1])):
            ci = si[labels[si] == cl]
            r = dict(node=cl, time=float(tt), cluster=cl, n_cells=int(len(ci)), mass=float(len(ci) / len(si)), rows=ci)
            nodes.append(r); rows_nd.append(r)
            expr_nd.append(np.asarray(X[ci].mean(axis=0)).ravel()); pca_nd.append(shared_pca[ci].mean(0))
        nodes_by_time[float(tt)] = nodes
    nd = ad.AnnData(X=np.vstack(expr_nd).astype(np.float32),
                    obs=pd.DataFrame([{k: v for k, v in r.items() if k != 'rows'} for r in rows_nd]).set_index('node'))
    nd.obsm['X_pca_node'] = np.vstack(pca_nd); nd.obs['cluster'] = nd.obs.cluster.astype('category')
    problem = TemporalProblem(nd).prepare(time_key='time', joint_attr='X_pca_node', a='mass', b='mass').solve(max_iterations=100000)
    transitions, conv = {}, []
    for a_, b_ in zip(times[:-1], times[1:]):
        tab = problem.cell_transition(source=a_, target=b_, source_groups='cluster', target_groups='cluster', forward=True,
                                      aggregation_mode='annotation', normalize=True, key_added=None)
        m = np.zeros((len(nodes_by_time[a_]), len(nodes_by_time[b_])))
        for i, sn in enumerate(nodes_by_time[a_]):
            for j, tn in enumerate(nodes_by_time[b_]):
                if sn['cluster'] in tab.index and tn['cluster'] in tab.columns:
                    m[i, j] = float(tab.loc[sn['cluster'], tn['cluster']])
        m /= np.maximum(m.sum(axis=1, keepdims=True), 1e-300); transitions[(a_, b_)] = m
        conv.append(bool(problem[a_, b_].solution.converged))   # recorded, not required (03_t1d_keepribo_prep.py)
    idx, _ = maximum_probability_path([float(v) for v in times], nodes_by_time, transitions)
    path = [nodes_by_time[float(tt)][k] for tt, k in zip(times, idx)]
    prow = np.concatenate([p['rows'] for p in path]); pt = np.concatenate([[k] * len(p['rows']) for k, p in enumerate(path)])
    return prow, pt, np.asarray(times, float), dict(nodes=[p['node'] for p in path], converged=conv, all_converged=all(conv))


def profiles_realtime(D, X, cells):
    """PROFILE UNIT: individuals with exactly the same sampling times pooled into one profile, otherwise one per individual.
    Per (profile, time) local PCA + default Leiden; shared PCA over all analysed cells for node centroids; OT path per profile."""
    import anndata as ad, scanpy as sc
    obs = D['obs']; t = obs.time.to_numpy(float); dn = obs.donor.astype(str).to_numpy()
    tsets = {d: tuple(sorted(set(t[cells][dn[cells] == d].tolist()))) for d in sorted(set(dn[cells]))}
    units = {}
    for d, ts in tsets.items():
        units.setdefault(ts, []).append(d)
    g = ad.AnnData(X=X[cells]); sc.pp.pca(g); shared = np.zeros((X.shape[0], g.obsm['X_pca'].shape[1])); shared[cells] = g.obsm['X_pca']
    labels = np.empty(X.shape[0], dtype=object); prof, names, paths = [], [], {}
    for ts, ds in units.items():
        rows = cells[np.isin(dn[cells], ds)]; pname = '+'.join(ds)
        for tt in ts:
            idx = rows[t[rows] == tt]; loc = ad.AnnData(X=X[idx]); sc.pp.pca(loc); sc.pp.neighbors(loc); sc.tl.leiden(loc)
            labels[idx] = [f'{pname}|{tt:g}_C{v}' for v in loc.obs.leiden.astype(str).to_numpy()]
        prow, pt, times, path = ot_profile(X, shared, labels, rows, t)
        prof.append((prow, pt, times)); names.append(pname); paths[pname] = path
    return prof, names, paths


def model_inputs(D, out, workdir, time_type, cells=None):
    """Clustering inputs. Features: filter + HVG on all analysed cells. Profiles: pseudotime = one graph over all cells, pooled pieces;
    real time = the PROFILE UNIT rule. Each profile is one clustering unit with its own inputs (basis fitted on its curve cells)."""
    obs = D['obs']; cells = np.arange(len(obs)) if cells is None else cells
    X, names, qc = features_for(D)
    if time_type == 'pseudotime':
        prof = profiles_pseudotime(D, X, names, workdir); labels = ['all']; paths = {}
    else:
        prof, labels, paths = profiles_realtime(D, X, cells)
    S_ppi, ginfo = M.ppi_graph(names, D['species'], D['ppi_files'], D.get('aliases'))
    units = []
    for p_, lab in zip(prof, labels):
        arr, fz, basis = MI.build(X.astype(np.float64), [p_], [lab])
        arr.update(genes=names, matrix=arr['points_0'])
        u = Path(out) / (lab if len(prof) > 1 else ''); u.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(u / 'inputs.npz', **arr); sp.save_npz(u / 'graph_S.npz', S_ppi)
        np.savez_compressed(u / 'trajectory_cells.npz', rows=np.asarray(p_[0], int), bins=np.asarray(p_[1], int), times=np.asarray(p_[2], float))
        _write(u, 'inputs.json', dict(feature_qc=qc, ppi=ginfo, profile=lab, path=paths.get(lab), curve_cells=int(len(p_[0])),
                                      analysed_cells=int(len(cells))))
        units.append(u)
    return units


def comparator_inputs(D, out, workdir, time_type):
    """observed.csv + scstem_in/ for every clustering unit under `out` (see generhythm.comparators). scSTEM gets the unit's
    analysed cells: pseudotime = the cells of the Monocle3 graph (its input folder is linked); real time = all analysed cells of the
    unit's individuals (all their sampling times). Features = the same filter + HVG call as model_inputs (deterministic)."""
    from . import comparators as CP
    units = sorted({p.parent for p in Path(out).rglob('inputs.npz') if 'work' not in p.relative_to(out).parts})
    obs = D['obs']; X, names, _ = features_for(D, np.arange(len(obs))); dn = obs.donor.astype(str).to_numpy()
    for u in units:
        a = np.load(u / 'inputs.npz', allow_pickle=True)
        assert (a['genes'].astype(str) == names).all(), 'feature list differs from the unit inputs'
        pd.DataFrame({'gene': names, 'alias': D.get('aliases', names)}).to_csv(u / 'aliases.tsv', sep='\t', index=False)
        if time_type == 'pseudotime':
            CP.write_unit_files(u, None, None, monocle_inputs=Path(workdir) / 'groups/all/inputs'); continue
        rows = np.flatnonzero(np.isin(dn, str(a['profiles'][0]).split('+')))
        CP.write_unit_files(u, X[rows], obs.index.astype(str).to_numpy()[rows])
    return units


def train_model(out, seeds=None, device=None):
    """Train the LightGCN-VAE across seeds on <out>/inputs.npz and save checkpoints + latent embeddings to <out>/models."""
    import torch
    a = dict(np.load(Path(out) / 'inputs.npz', allow_pickle=True))
    S_ppi = sp.load_npz(Path(out) / 'graph_S.npz').tocsr()
    dev = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return M.train(a, S_ppi, Path(out) / 'models', seeds=seeds, device=dev)


def cluster_genes(out, seeds=None):
    """Run default Leiden clustering and evaluation metrics on saved trained embeddings in <out>/models."""
    a = dict(np.load(Path(out) / 'inputs.npz', allow_pickle=True))
    use_seeds = list(M.SEEDS) if seeds is None else list(seeds)
    rows = []
    for s in use_seeds:
        nat_path = Path(out) / f'models/seed_{s}/native.npy'
        if not nat_path.exists():
            raise FileNotFoundError(
                f'Missing trained embedding {nat_path}. Run `PL.train_model({str(out)!r})` before `PL.cluster_genes`.'
            )
        nat = np.load(nat_path)
        r = CL.evaluate(a['matrix'], nat[0])
        np.save(Path(out) / f'models/seed_{s}/leiden_labels.npy', r['full']['labels'])
        for tag in ('full', 'masked'):
            rows.append(dict(seed=s, latent=tag, k=r[tag]['k'], CH_z=r[tag]['CH_z'], DB_z=r[tag]['DB_z'], coexpression_z=r[tag]['coexpression_z']))
    df = pd.DataFrame(rows)
    _write(out, 'clustering_scores.tsv', df)
    return df


def train_and_cluster(out, seeds=None):
    """Convenience wrapper calling `train_model` followed by `cluster_genes`."""
    train_model(out, seeds=seeds)
    return cluster_genes(out, seeds=seeds)


# =============================================================================================== perturbation (Fig. 6)
def perturb_prepare(D, out, workdir, time_type, design, extra_model_features=()):
    """CPU stage of Fig. 6. design 'group' or 'individual' (see generhythm.perturbation).
    extra_model_features: features appended to the model after the HVG call (PDAC: the 8 FDA drug-target genes, approved).
    Writes inputs.npz, graph_S.npz and prepared.pkl (model matrix, frozen encoder, cell basis, observed and null pairs)."""
    import pickle
    obs = D['obs']; t = obs.time.to_numpy(float) if 'time' in obs else None; donor = obs.donor.astype(str).to_numpy()
    is_case_all = obs.group.eq('case').to_numpy()
    XL = _log(D)
    _, _, qc = features_for(D); sel = D['_sel']
    feats = np.asarray(D['features']).astype(str)
    measured, in_hvg = set(feats), set(feats[sel])   # extra features = those measured but not among the HVGs
    extra = [int(np.flatnonzero(feats == g)[0]) for g in extra_model_features if g in measured and g not in in_hvg]
    msel = np.sort(np.r_[sel, extra]).astype(int)
    Xh, Xm, names = XL[:, sel].tocsr(), XL[:, msel].tocsr().astype(np.float64), feats[msel]
    if time_type == 'pseudotime':
        ids = obs.index.astype(str).to_numpy(); row_of = pd.Series(np.arange(len(obs)), index=ids); task = Path(workdir); grp = []
        for g in ('case', 'control'):
            tdir = task / f'groups/{g}/trajectory'
            if not (tdir / 'cell_monocle.tsv').exists():
                r = np.flatnonzero(obs.group.eq(g).to_numpy()); PT.write_monocle_inputs(task, g, Xh[r], ids[r], feats[sel]); PT.run_monocle(task, g)
            grp.append(PT.pseudotime_group(tdir, row_of, donor, D.get('donor_key'))[0])
        pooled = PT.pooled_pieces(grp)
    else:
        rc = realtime_cells(obs)
        pooled = [PT.realtime_group(rc[is_case_all[rc]], t[rc[is_case_all[rc]]]), PT.realtime_group(rc[~is_case_all[rc]], t[rc[~is_case_all[rc]]])]
    if design == 'group':
        profiles, labels = pooled, ['case', 'control']
        rs = drg.RankSwap(pooled, seed=D.get('null_seed', drg.SEED))
        nulls = [[(rs.rows[c], a, rs.coord[k]) for c, a, k in rs.shuffle(i)[0]] for i in range(PB.SHUFFLES)]
        observed = pooled
    else:
        profiles, labels = [], []
        if time_type == 'pseudotime':
            for rows, pos, rel in grp:
                b = np.clip((pos * PT.NPOINTS).astype(int), 0, PT.NPOINTS - 1)
                for d in sorted(set(donor[rows])):
                    m = donor[rows] == d
                    profiles.append((rows[m], b[m], np.array([rel[m][b[m] == k][0] for k in range(PT.NPOINTS)]))); labels.append(d)
            ev_rows = np.concatenate([pooled[0][0], pooled[1][0]]); stratum = np.concatenate([pooled[0][1], pooled[1][1]])
            S, coord = PT.NPOINTS, pooled[0][2]
        else:
            for d in sorted(set(donor)):
                r = np.flatnonzero(donor == d); profiles.append(PT.realtime_group(r, t[r])); labels.append(d)
            ev_rows = np.concatenate([pooled[0][0], pooled[1][0]])
            S = min(len(pooled[0][2]), len(pooled[1][2]))
            sd, sh = PB.strata_pair(pooled[0][0], t[pooled[0][0]], pooled[1][0], t[pooled[1][0]], S)
            stratum = np.concatenate([sd, sh]); coord = np.linspace(0.0, 1.0, S)
        dis = is_case_all[ev_rows]
        observed = PB.stratum_layout(ev_rows, stratum, dis, S, coord)
        nulls = []
        for i in range(PB.SHUFFLES):
            rng = np.random.default_rng([PB.STRATUM_SEED, 4343, int(i)]); lab = dis.copy()
            for b in range(S):
                ix = np.flatnonzero(stratum == b); lab[ix] = rng.permutation(dis[ix])
            nulls.append(PB.stratum_layout(ev_rows, stratum, lab, S, coord))
    arr, fz, basis = MI.build(Xm, profiles, labels)
    S_ppi, ginfo = M.ppi_graph(names, D['species'], D['ppi_files'], D.get('aliases'))
    arr.update(genes=names); Path(out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / 'inputs.npz', **arr); sp.save_npz(Path(out) / 'graph_S.npz', S_ppi)
    with open(Path(out) / 'prepared.pkl', 'wb') as fh:
        pickle.dump(dict(Xm=Xm, names=names, fz=fz, basis=basis, observed=observed, nulls=nulls), fh, protocol=4)
    _write(out, 'Prepared.json', dict(design=design, time_type=time_type, feature_qc=qc, ppi=ginfo, profiles=labels,
                                      model_features=int(len(names)), extra=[str(feats[i]) for i in extra],
                                      extra_requested=list(extra_model_features), extra_not_measured=[g for g in extra_model_features if g not in measured],
                                      observed_cells=[int(len(o[0])) for o in observed]))


def run_perturbation(out, families, device=None):
    """Run exact one-hop knockout perturbation, Westfall-Young maxT, and Wilcoxon DE using frozen models in <out>/models.

    Requires trained checkpoints from `PL.train_model(out)`. `families(names)` -> `{family: (sets, labels, centred)}`.
    """
    import pickle, torch
    a = dict(np.load(Path(out) / 'inputs.npz', allow_pickle=True)); S_ppi = sp.load_npz(Path(out) / 'graph_S.npz').tocsr()
    missing = [s for s in M.SEEDS if not (Path(out) / f'models/seed_{s}/model.pt').exists()]
    if missing:
        raise FileNotFoundError(
            f'Missing trained checkpoints for seeds {missing} in {Path(out) / "models"}. '
            f'Run `PL.train_model({str(out)!r})` before `PL.run_perturbation`.'
        )
    with open(Path(out) / 'prepared.pkl', 'rb') as fh:
        P = pickle.load(fh)
    Xm, names, observed = P['Xm'], P['names'], P['observed']
    dev = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    models = M.load_models(a, S_ppi, Path(out) / 'models', device=dev)
    tables, obs_s, perm = PB.run(Xm, a, P['fz'], P['basis'], S_ppi, models, families(names), observed, P['nulls'], dev)
    np.savez_compressed(Path(out) / 'scores.npz', observed=obs_s, perm=perm)
    de_rows = np.concatenate([observed[0][0], observed[1][0]])
    de = drg.wilcoxon(Xm, names, de_rows, np.r_[np.ones(len(observed[0][0]), bool), np.zeros(len(observed[1][0]), bool)])
    _write(out, 'DE_wilcoxon.tsv', de)
    sig_de = set(de.names[(de.pvals_adj < .05) & (de.logfoldchanges.abs() > 1)].astype(str))
    for fam, tb in tables.items():
        if fam == 'gene':
            tb['DE_significant'] = tb.target.isin(sig_de)
        _write(out, f'perturbation__{fam}.tsv', tb.sort_values(['minus_log10_FDR', 'z'], ascending=[False, False]))
    _write(out, 'Summary.json', dict(json.loads((Path(out) / 'Prepared.json').read_text()), family_sizes={f: len(tb) for f, tb in tables.items()},
                                     significant={f: int((tb.adjusted_P_maxT < .05).sum()) for f, tb in tables.items()}))
    (Path(out) / 'SCORED').write_text('passed\n')
    return tables


def perturb_score(out, families):
    """Convenience wrapper calling `train_model` followed by `run_perturbation`."""
    train_model(out)
    return run_perturbation(out, families)
