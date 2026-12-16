"""External bulk-cohort survival validation of a gene panel (Fig. 6 panel f).

Multi-cohort external PDAC bulk survival validation (8 strictly deduplicated international cohorts):
`eval_loco` and `benchmark` are that script's `eval_loco` and `main()` with only the data loading, the marker list and the output
folder lifted out (they are the arguments now); `zscore_df` is build_and_bench_multicohort_pdac.zscore_df, verbatim. The cohorts
themselves come from a dataset adapter (datasets/pdac_bulk.py). Nothing about the statistics changed.

Design, unchanged: leave-one-cohort-out CV; per training set a cohort-stratified L2-penalised Cox model (lifelines, penalizer 5.0 /
10.0 / 20.0) on the z-scored panel; the held-out cohort is split at its own median risk (and at the training median as a sensitivity);
log-rank on the pooled out-of-fold labels, cohort-stratified Cox for HR, Harrell C on the pooled out-of-fold score; a strict zero-shot
arm (train on the first cohort only); and an empirical null of `n_random` size-matched random gene sets drawn from the genes common to
every cohort, through the exact same LOCO-CV (the P values this null gives are the ones the manuscript reports - a panel is only
claimed to work if it beats random genes, memory survival-no-leak-20261129).

Needs lifelines (extra "survival"). No cell-level or individual-level information enters: these are published bulk cohorts.
"""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

G_Z = G_T = G_E = G_C = G_NAMES = None


def zscore_df(df):
    arr = df.to_numpy(float)
    mu = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1)
    sd = np.where((sd > 1e-12) & np.isfinite(sd), sd, 1.0)
    z = (arr - mu) / sd
    z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(z, index=df.index, columns=df.columns)


def load_results(out_dir):
    """Read back what `benchmark` wrote: (results dict, out-of-fold arrays) - the figure scripts plot from these."""
    res = json.loads((Path(out_dir) / 'final8_pdac_loco_results.json').read_text())
    with open(Path(out_dir) / 'final8_pdac_oof.pkl', 'rb') as f:
        oof = pickle.load(f)
    return res, oof


def set_pooled(Z, T, E, C, names):
    """Install the pooled cohort matrix the workers read (module globals; ProcessPoolExecutor forks)."""
    global G_Z, G_T, G_E, G_C, G_NAMES
    G_Z, G_T, G_E, G_C, G_NAMES = Z, T, E, C, names


def eval_loco(args):
    gidx, pen = args
    Zm = G_Z[:, gidx]
    oof_sc = np.zeros(len(G_T)); oof_hi_w = np.zeros(len(G_T), bool); oof_hi_tr = np.zeros(len(G_T), bool)
    per_c = {}
    for nm in G_NAMES:
        te = (G_C == nm); tr = ~te
        d_tr = pd.DataFrame(Zm[tr], columns=[f'g{i}' for i in range(len(gidx))])
        d_tr['T'] = G_T[tr]; d_tr['E'] = G_E[tr]; d_tr['cohort'] = G_C[tr]
        beta = CoxPHFitter(penalizer=pen).fit(d_tr, 'T', 'E', strata=['cohort']).params_.to_numpy()
        sc_te = Zm[te] @ beta
        cut_tr = float(np.median(Zm[tr] @ beta))
        oof_sc[te] = sc_te
        oof_hi_w[te] = sc_te >= np.median(sc_te)
        oof_hi_tr[te] = sc_te >= cut_tr
        cph_m = CoxPHFitter().fit(pd.DataFrame({'T': G_T[te], 'E': G_E[te], 'hi': oof_hi_w[te].astype(float)}), 'T', 'E')
        ci_m = cph_m.confidence_intervals_.loc['hi']
        per_c[nm] = dict(
            n=int(te.sum()), events=int(G_E[te].sum()),
            p=float(logrank_test(G_T[te][~oof_hi_w[te]], G_T[te][oof_hi_w[te]],
                                 event_observed_A=G_E[te][~oof_hi_w[te]], event_observed_B=G_E[te][oof_hi_w[te]]).p_value),
            hr=float(np.exp(cph_m.params_['hi'])),
            hr_lo=float(np.exp(ci_m.iloc[0])), hr_hi=float(np.exp(ci_m.iloc[1])),
            c=float(concordance_index(G_T[te], -sc_te, G_E[te])))
    p_lr_w = float(logrank_test(G_T[~oof_hi_w], G_T[oof_hi_w], event_observed_A=G_E[~oof_hi_w], event_observed_B=G_E[oof_hi_w]).p_value)
    p_lr_tr = float(logrank_test(G_T[~oof_hi_tr], G_T[oof_hi_tr], event_observed_A=G_E[~oof_hi_tr], event_observed_B=G_E[oof_hi_tr]).p_value)
    cph_w = CoxPHFitter().fit(pd.DataFrame({'T': G_T, 'E': G_E, 'hi': oof_hi_w.astype(float), 'cohort': G_C}), 'T', 'E', strata=['cohort'])
    cph_tr = CoxPHFitter().fit(pd.DataFrame({'T': G_T, 'E': G_E, 'hi': oof_hi_tr.astype(float), 'cohort': G_C}), 'T', 'E', strata=['cohort'])
    cph_c = CoxPHFitter().fit(pd.DataFrame({'T': G_T, 'E': G_E, 'sc': oof_sc, 'cohort': G_C}), 'T', 'E', strata=['cohort'])
    ci_w = cph_w.confidence_intervals_.loc['hi']
    return dict(
        p_lr_w=p_lr_w, p_lr_tr=p_lr_tr,
        p_st_w=float(cph_w.summary.loc['hi', 'p']), hr_st_w=float(np.exp(cph_w.params_['hi'])),
        hr_st_w_lo=float(np.exp(ci_w.iloc[0])), hr_st_w_hi=float(np.exp(ci_w.iloc[1])),
        p_st_tr=float(cph_tr.summary.loc['hi', 'p']), hr_st_tr=float(np.exp(cph_tr.params_['hi'])),
        p_cont=float(cph_c.summary.loc['sc', 'p']), cindex=float(concordance_index(G_T, -oof_sc, G_E)),
        per_c=per_c, oof_sc=oof_sc, oof_hi_w=oof_hi_w, oof_hi_tr=oof_hi_tr)


def benchmark(cohorts, markers, cohort_order, out_dir, excluded_for_dedup=(), penalizers=(5.0, 10.0, 20.0),
              n_random=200, workers=4, seed=2026):
    """Run the whole panel-f benchmark on the given cohorts and write final8_pdac_loco_results.json / final8_pdac_oof.pkl."""
    summary_rows = []
    common_genes = None
    for nm in cohort_order:
        c = cohorts[nm]
        X = c['X'].loc[:, ~c['X'].columns.duplicated()]
        X = X[X.columns[X.std(ddof=1).fillna(0) > 1e-12]]
        c['X'] = X; c['Z'] = zscore_df(X)
        mp = sum(g in X.columns for g in markers)
        common_genes = set(X.columns) if common_genes is None else (common_genes & set(X.columns))
        summary_rows.append(dict(cohort=nm, n=len(c['T']), events=int(c['E'].sum()), n_genes=X.shape[1],
                                 markers_present=int(mp), median_os_days=float(np.median(c['T']))))
    common_genes = sorted(common_genes)
    common_markers = [g for g in markers if g in common_genes]

    # Overlap audit: no cohort pair may share samples.
    norm_mats = {}
    for nm in cohort_order:
        A = cohorts[nm]['Z'][common_genes].to_numpy(float)
        norm_mats[nm] = (A - A.mean(1, keepdims=True)) / (A.std(1, keepdims=True) + 1e-12)
    max_r_all, n_dup_85, n_pairs = 0.0, 0, 0
    for i in range(len(cohort_order)):
        for j in range(i + 1, len(cohort_order)):
            Cmat = (norm_mats[cohort_order[i]] @ norm_mats[cohort_order[j]].T) / len(common_genes)
            max_r_all = max(max_r_all, float(Cmat.max()))
            n_dup_85 += int((Cmat.max(axis=1) > 0.85).sum())
            n_pairs += 1
    print(f'=== {len(cohort_order)} COHORTS: n={sum(r["n"] for r in summary_rows)}, ev={sum(r["events"] for r in summary_rows)}, '
          f'common_genes={len(common_genes)}, common_markers={len(common_markers)}/{len(markers)} ===', flush=True)
    print(f'  ALL {n_pairs} PAIRS OVERLAP AUDIT: max_r={max_r_all:.3f}, pairs>0.85={n_dup_85}', flush=True)

    all_cols = sorted(set(common_genes) | set(markers))
    Z_list, T_list, E_list, C_list = [], [], [], []
    for nm in cohort_order:
        c = cohorts[nm]
        Z_list.append(c['Z'].reindex(columns=all_cols, fill_value=0.0).to_numpy(float))
        T_list.append(c['T']); E_list.append(c['E']); C_list.extend([nm] * len(c['T']))
    set_pooled(np.vstack(Z_list), np.concatenate(T_list), np.concatenate(E_list), np.array(C_list), list(cohort_order))

    idx_cm = np.array([all_cols.index(g) for g in common_markers])
    idx_all = np.array([all_cols.index(g) for g in markers])
    idx_pool = np.array([all_cols.index(g) for g in common_genes])

    print(f'\n=== 1. LOCO-CV (COMMON {len(common_markers)} MARKERS) ===', flush=True)
    loco_cm = {}; oof_cm = {}
    for pen in penalizers:
        r = eval_loco((idx_cm, pen))
        oof_cm[str(pen)] = dict(T=G_T, E=G_E, C=G_C, oof_sc=r.pop('oof_sc'), oof_hi_w=r.pop('oof_hi_w'), oof_hi_tr=r.pop('oof_hi_tr'))
        loco_cm[str(pen)] = r
        print(f"  {len(common_markers)}-gene LOCO pen={pen:4.1f}: LR(within)={r['p_lr_w']:.3e} (Strat P={r['p_st_w']:.3e}, "
              f"HR={r['hr_st_w']:.2f} [{r['hr_st_w_lo']:.2f}-{r['hr_st_w_hi']:.2f}]) | LR(train-cut)={r['p_lr_tr']:.3e} "
              f"(HR={r['hr_st_tr']:.2f}) | Cont-P={r['p_cont']:.3e} | C={r['cindex']:.3f}", flush=True)
        if pen == penalizers[0]:
            for nm, d in r['per_c'].items():
                print(f"    {nm:18s} (n={d['n']:3d}, ev={d['events']:3d}): P={d['p']:.3e}, HR={d['hr']:.2f} "
                      f"[{d['hr_lo']:.2f}-{d['hr_hi']:.2f}], C={d['c']:.3f}", flush=True)

    print(f'\n=== 2. LOCO-CV (ALL {len(markers)} MARKERS) ===', flush=True)
    loco_94 = {}; oof_94 = {}
    for pen in penalizers:
        r = eval_loco((idx_all, pen))
        oof_94[str(pen)] = dict(T=G_T, E=G_E, C=G_C, oof_sc=r.pop('oof_sc'), oof_hi_w=r.pop('oof_hi_w'), oof_hi_tr=r.pop('oof_hi_tr'))
        loco_94[str(pen)] = r
        print(f"  {len(markers)}-gene LOCO pen={pen:4.1f}: LR(within)={r['p_lr_w']:.3e} (Strat P={r['p_st_w']:.3e}, "
              f"HR={r['hr_st_w']:.2f}) | LR(train-cut)={r['p_lr_tr']:.3e} | Cont-P={r['p_cont']:.3e} | C={r['cindex']:.3f}", flush=True)

    # 3. Strict zero-shot: train on the first cohort only, predict the rest.
    print(f'\n=== 3. STRICT ZERO-SHOT EXTERNAL ({cohort_order[0]} -> {len(cohort_order) - 1} External Cohorts) ===', flush=True)
    tcga_m = (G_C == cohort_order[0]); ext_m = ~tcga_m
    Zm = G_Z[:, idx_cm]
    d_tr = pd.DataFrame(Zm[tcga_m], columns=[f'g{i}' for i in range(len(idx_cm))])
    d_tr['T'] = G_T[tcga_m]; d_tr['E'] = G_E[tcga_m]
    beta_t = CoxPHFitter(penalizer=penalizers[0]).fit(d_tr, 'T', 'E').params_.to_numpy()
    cut_t = float(np.median(Zm[tcga_m] @ beta_t))
    sc_e = Zm[ext_m] @ beta_t
    T_e, E_e, C_e = G_T[ext_m], G_E[ext_m], G_C[ext_m]
    hi_ew = np.zeros(len(T_e), bool)
    for nm in cohort_order[1:]:
        m = (C_e == nm); hi_ew[m] = sc_e[m] >= np.median(sc_e[m])
    hi_ef = sc_e >= cut_t
    p_ew = float(logrank_test(T_e[~hi_ew], T_e[hi_ew], event_observed_A=E_e[~hi_ew], event_observed_B=E_e[hi_ew]).p_value)
    p_ef = float(logrank_test(T_e[~hi_ef], T_e[hi_ef], event_observed_A=E_e[~hi_ef], event_observed_B=E_e[hi_ef]).p_value)
    cph_ew = CoxPHFitter().fit(pd.DataFrame({'T': T_e, 'E': E_e, 'hi': hi_ew.astype(float), 'cohort': C_e}), 'T', 'E', strata=['cohort'])
    cph_ef = CoxPHFitter().fit(pd.DataFrame({'T': T_e, 'E': E_e, 'hi': hi_ef.astype(float), 'cohort': C_e}), 'T', 'E', strata=['cohort'])
    ci_e = float(concordance_index(T_e, -sc_e, E_e))
    print(f"  zero-shot (n={len(T_e)}, ev={int(E_e.sum())}, pen={penalizers[0]}): within-med LR P={p_ew:.3e} "
          f"(Strat P={cph_ew.summary.loc['hi','p']:.3e}, HR={np.exp(cph_ew.params_['hi']):.2f}) | "
          f"fixed-cut LR P={p_ef:.3e} (HR={np.exp(cph_ef.params_['hi']):.2f}) | C={ci_e:.3f}", flush=True)

    # 4. Empirical null: size-matched random gene sets under the exact same LOCO-CV.
    print(f'\n=== 4. {n_random} RANDOM {len(idx_cm)}-GENE SETS (LOCO-CV, pen={penalizers[0]}, {workers} workers) ===', flush=True)
    rng = np.random.default_rng(seed)
    tasks = [(rng.choice(idx_pool, size=len(idx_cm), replace=False), penalizers[0]) for _ in range(n_random)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rrs = list(ex.map(eval_loco, tasks))
    rc = np.array([r['cindex'] for r in rrs])
    rp = np.array([r['p_lr_w'] for r in rrs])
    rptr = np.array([r['p_lr_tr'] for r in rrs])
    rhr = np.array([r['hr_st_w'] for r in rrs])
    rcont = np.array([r['p_cont'] for r in rrs])
    obs5 = loco_cm[str(penalizers[0])]
    emp = dict(
        n_rand=n_random, pen=penalizers[0],
        rand_c_mean=float(rc.mean()), rand_c_sd=float(rc.std()),
        rand_p_w_median=float(np.median(rp)), rand_p_tr_median=float(np.median(rptr)),
        rand_cont_p_median=float(np.median(rcont)),
        rand_hr_mean=float(rhr.mean()), rand_hr_sd=float(rhr.std()),
        emp_p_cindex=float((np.sum(rc >= obs5['cindex']) + 1) / (n_random + 1)),
        emp_p_lr_w=float((np.sum(rp <= obs5['p_lr_w']) + 1) / (n_random + 1)),
        emp_p_lr_tr=float((np.sum(rptr <= obs5['p_lr_tr']) + 1) / (n_random + 1)),
        emp_p_cont=float((np.sum(rcont <= obs5['p_cont']) + 1) / (n_random + 1)),
        emp_p_hr=float((np.sum(rhr >= obs5['hr_st_w']) + 1) / (n_random + 1)),
    )
    print(f"  vs {n_random} random {len(idx_cm)}-gene sets: rand C={rc.mean():.3f}+-{rc.std():.3f} (emp P={emp['emp_p_cindex']:.4f}) | "
          f"rand med LR P={np.median(rp):.3e} (emp P={emp['emp_p_lr_w']:.4f}) | "
          f"rand med Cont-P={np.median(rcont):.3e} (emp P={emp['emp_p_cont']:.4f}) | "
          f"rand HR={rhr.mean():.2f}+-{rhr.std():.2f} (emp P={emp['emp_p_hr']:.4f})", flush=True)

    out = dict(
        cohorts=summary_rows, n_total=int(len(G_T)), events_total=int(G_E.sum()),
        n_common_genes=len(common_genes), n_common_markers=len(common_markers),
        overlap_audit=dict(n_pairs=n_pairs, max_r=max_r_all, pairs_gt_085=n_dup_85),
        excluded_for_dedup=list(excluded_for_dedup),
        loco_common=loco_cm, loco_94=loco_94,
        tcga_to_7ext=dict(n_ext=int(len(T_e)), events_ext=int(E_e.sum()),
                          lr_p_within=p_ew, strat_p_within=float(cph_ew.summary.loc['hi', 'p']),
                          strat_hr_within=float(np.exp(cph_ew.params_['hi'])),
                          lr_p_fixedcut=p_ef, strat_p_fixedcut=float(cph_ef.summary.loc['hi', 'p']),
                          strat_hr_fixedcut=float(np.exp(cph_ef.params_['hi'])),
                          cindex=ci_e),
        random_200_hvg_loco5=emp,
    )
    (out_dir / 'final8_pdac_loco_results.json').write_text(json.dumps(out, indent=2))
    with open(out_dir / 'final8_pdac_oof.pkl', 'wb') as f:
        pickle.dump(dict(oof_cm=oof_cm, oof_94=oof_94,
                         tcga_ext=dict(T=T_e, E=E_e, C=C_e, sc=sc_e, hi_w=hi_ew, hi_f=hi_ef)), f)
    print('\nSAVED final8_pdac_loco_results.json AND final8_pdac_oof.pkl OK!', flush=True)
    return out
