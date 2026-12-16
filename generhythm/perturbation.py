"""In-silico knockout and its null (Fig. 6). Scoring and maxT are the code of prepare_and_score_fig6_461.py (PDAC) /
02_run_allen_f6.py (Allen), which are the same computation; gene targets are sets of one gene.

  knockout   the target genes' inputs are set to the branch nulls RAW_NULLS (0, 0.5, 0) and the exact one-hop graph update is applied
  score      per seed: sum over receiving genes of (|zD - zH| before - |zKO - zH| after) / G on the Zsc latent; mean over the 10 seeds
  null       100 re-drawn disease / control pairs (design-specific, below); Westfall-Young maxT, empirical up to the 95th percentile of
             the null maximum, Gumbel tail above; FWER < 0.05. Gene targets are centred at the median gene effect (tau); drug and
             pathway sets are not (as in the PDAC figure script).

Two permutation null designs are supported:
  'group'       train on the two DRG group curves, score that pair, null = 100 RankSwap draws of the DRG engine (PDAC design)
  'individual'  train on per-individual profiles, score the pooled pair of equal-count strata, null = 100 within-stratum label
                shuffles, rng [20261212, 4343, i] (Allen design); strata = the 10 pieces (pseudotime) or S equal-count time strata,
                S = the smaller number of sampling times of the two groups (real time)
"""
import numpy as np
import pandas as pd
import torch
from scipy import stats

from .core.features import bin_means
from .core.model import encode_dense_gpu
from .model import operator
from . import model_inputs as MI

SHUFFLES = 100
STRATUM_SEED = 20261212


# ------------------------------------------------------------------------------------------------ pair features
def pair_features(X, fz, basis, pair):
    """pair = [(rows, point, coord)] x 2 (disease first) -> the three input blocks of each curve."""
    out = []
    for rows, point, coord in pair:
        m = bin_means(X, rows, point, len(coord))
        E = MI.project(X, rows, basis)
        t, f, _ = fz.apply(m, MI.rescale(coord), E)          # time + frequency blocks; the cell block is the raw projection E
        out.append([t, f, E.astype(np.float32)])
    return out


def strata_pair(rows_d, t_d, rows_h, t_h, S):
    """Equal-count strata per group on the rescaled time (01_prep_allen_f6.py): returns stratum of each cell and the pair layout."""
    def strata(t):
        u = (t - t.min()) / (t.max() - t.min())
        qs = np.quantile(u, np.linspace(0, 1, S + 1)); qs[0] -= 1e-9; qs[-1] += 1e-9
        return np.clip(np.searchsorted(qs, u, side='right') - 1, 0, S - 1)
    return strata(np.asarray(t_d, float)), strata(np.asarray(t_h, float))


def stratum_layout(rows, stratum, is_dis, S, coord):
    coord = np.asarray(coord, float)
    out = []
    for m in (is_dis, ~is_dis):
        valid = np.bincount(stratum[m], minlength=S) > 0
        assert valid.sum() >= 3
        keep = valid[stratum[m]]
        remap = np.cumsum(valid) - 1
        out.append((rows[m][keep], remap[stratum[m][keep]], coord[valid]))
    return out


# ------------------------------------------------------------------------------------------------ scoring (exact one-hop KO)
def chunks_for_sets(M_w, sets, device, step=256):
    """build_chunk() of prepare_and_score_fig6_461.py for target sets (lists of gene indices)."""
    M_csc = M_w.tocsc(); out = []
    for a_ in range(0, len(sets), step):
        b_ = min(len(sets), a_ + step)
        row_pat, row_h, e_dst, e_src, e_w = [], [], [], [], []
        r_offset = 0
        for u_idx in range(a_, b_):
            t_arr = np.asarray(sets[u_idx], np.int64)
            recs = np.unique(np.concatenate([M_csc.indices[M_csc.indptr[t]:M_csc.indptr[t + 1]] for t in t_arr]))
            rmap = {int(r): i for i, r in enumerate(recs)}
            row_pat.append(np.full(len(recs), u_idx - a_, np.int64)); row_h.append(recs.astype(np.int64))
            for t in t_arr:
                s0, s1 = M_csc.indptr[t], M_csc.indptr[t + 1]
                rs = M_csc.indices[s0:s1]
                e_dst.append(np.array([r_offset + rmap[int(r)] for r in rs], np.int64))
                e_src.append(np.full(len(rs), int(t), np.int64)); e_w.append(M_csc.data[s0:s1].astype(np.float32))
            r_offset += len(recs)
        T = lambda v: torch.from_numpy(np.concatenate(v)).to(device)
        out.append((a_, b_, dict(n_pat=b_ - a_, row_pat_t=T(row_pat), row_h_t=T(row_h), e_dst_t=T(e_dst), e_src_t=T(e_src), e_w_t=T(e_w))))
    return out


def score_pair(models, M_dense, chunks, n_sets, G, fD, fH, device):
    """score_pair_zsc() of prepare_and_score_fig6_461.py."""
    S = np.zeros(n_sets, np.float64)
    with torch.no_grad():
        for C in models:
            m, cz, mz = C['model'], C['cols_z_t'], C['mu_z_t']
            natD, hD, mhD = encode_dense_gpu(m, fD, M_dense, device)
            natH, _, _ = encode_dense_gpu(m, fH, M_dense, device)
            zD = (natD - mz) * cz; zH = (natH - mz) * cz
            bef = torch.linalg.vector_norm(zD - zH, dim=1)
            for a1, b1, bt in chunks:
                parts = []
                for b, ghead in enumerate(m.gcn_heads()):
                    dh = C['h_ko_1'][b][None, :] - hD[b]
                    mh_new = mhD[b][bt['row_h_t']].clone()
                    mh_new.index_add_(0, bt['e_dst_t'], dh[bt['e_src_t']] * bt['e_w_t'][:, None])
                    parts.append(ghead.from_propagated(mh_new)[0])
                zP = (torch.cat(parts, dim=1) - mz) * cz
                aft = torch.linalg.vector_norm(zP - zH[bt['row_h_t']], dim=1)
                acc = torch.zeros(bt['n_pat'], dtype=torch.float64, device=device)
                acc.scatter_add_(0, bt['row_pat_t'], (bef[bt['row_h_t']] - aft).to(torch.float64))
                S[a1:b1] += acc.cpu().numpy() / G
    return S / len(models)


def maxT(obs_, perm_, tau, taun):
    """maxT() of prepare_and_score_fig6_461.py, verbatim."""
    n = len(perm_)
    mu = perm_.mean(0)
    E = obs_ - mu
    Tn = perm_ - mu - taun
    To = E - tau
    s = Tn.std(0, ddof=1)
    s1 = Tn.sum(0)
    s2 = (Tn ** 2).sum(0)
    m = (s1 - Tn) / (n - 1)
    v = ((s2 - Tn ** 2) - (n - 1) * m ** 2) / (n - 2)
    ok = (s > 1e-15) & (v > 0).all(0)
    Z = np.where(ok, (Tn - m) / np.sqrt(np.where(v > 0, v, 1.)), -np.inf)
    z = np.where(ok, (To - Tn.mean(0)) / np.where(ok, s, 1.), 0.)
    mx = Z.max(1)
    c = float(np.sort(mx)[int(np.ceil(.95 * (n + 1))) - 1])
    p0 = (1 + int((mx > c).sum())) / (n + 1)
    g = stats.gumbel_r.fit(mx)
    emp = (1 + (mx[:, None] >= z[None]).sum(0)) / (n + 1)
    tail = p0 * np.exp(stats.gumbel_r.logsf(z, *g) - stats.gumbel_r.logsf(c, *g))
    adj = np.where(ok, np.where(z > c, tail, emp), 1.)
    assert ((adj < .05) == (ok & (z > c))).all()
    lq = np.log10(np.maximum(adj, 1e-300))
    return E, z, lq, adj, ok


def family_table(obs, perm, names, centred):
    """Gene family: tau = median effect, taun = per-draw median (centred=True); drug / pathway families: tau = taun = 0."""
    if centred:
        tau = float(np.median(obs - perm.mean(0))); taun = np.median(perm - perm.mean(0), axis=1)[:, None]
    else:
        tau, taun = 0.0, 0.0
    E, z, lq, adj, ok = maxT(obs, perm, tau, taun)
    return pd.DataFrame(dict(target=names, effect_E=E, z=z, minus_log10_FDR=-lq, adjusted_P_maxT=adj, tested=ok))


def run(X, inputs, fz, basis, S_ppi, models, families, observed_pair, null_pairs, device):
    """families: {name: (list of target sets as gene-index lists, display names, centred)}; observed_pair / null_pairs: layouts.
    Returns {family: table}."""
    G = inputs['time'].shape[1]
    M_w, _ = operator(S_ppi, inputs['curves'])
    M_dense = torch.from_numpy(M_w.toarray().astype(np.float32)).to(device)
    allsets = [s for f in families.values() for s in f[0]]
    chunks = chunks_for_sets(M_w, allsets, device)
    def one(pair):
        fD, fH = pair_features(X, fz, basis, pair)
        return score_pair(models, M_dense, chunks, len(allsets), G, fD, fH, device)
    obs = one(observed_pair)
    perm = np.stack([one(p) for p in null_pairs])
    out, a = {}, 0
    for name, (sets, labels, centred) in families.items():
        b = a + len(sets)
        out[name] = family_table(obs[a:b], perm[:, a:b], labels, centred); a = b
    return out, obs, perm
