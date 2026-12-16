"""Differential rhythm test (DRG / DRP): unified engine for real time-series, pseudotime, and spatial curves.

The engine is rs_core (generhythm/core/rankswap.py, verbatim) with its point layout written for any point set:
  - rs_core fixes 10 points per group and one shared coordinate; real-time groups have their own sampling times. Here each group
    carries (rows, point index, coordinate); grid = linspace(first, last point, 10) per group; periods = geomspace(0.5, 1, 10) x the
    shorter span (0-1 axis: 0.5-1; Allen days: 17.5-35 d), as in the spec row "Grid / periods".
  - layout / shuffle / power / statistics / zp / bh are the rs_core lines with NPOINTS, GRID, PERIODS, WEIGHTS taken per group.
    For 10-point groups on a 0-1 coordinate (pseudotime pieces, spatial windows) this is exactly rs_core: tests/test_equivalence.py
    compares observed statistics, every null draw and the final table against rs_core.RankSwap bit for bit.
Null: RankSwap (pool both groups, permute, each cell keeps its rank position inside its own group and is placed at the same rank
position of the other group, frozen points; redraw (sub-seed r) only if a point gets < 5 cells), 1000 draws, per-draw seeds
[20261210, 4242, i(, r)]. z vs null mean / SD, normal-tail P (W1 upper tail, other endpoints two-sided), BH; no positive-cell
threshold; features with a non-finite statistic or null are untestable (P = NaN, outside BH).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from scipy.special import logit

from .core import rankswap as RS
from .core.wavelet import raw_cwt, morlet_boundary_reliability

SEED = 20261210
DRAWS = 1000
N_GRID = 10
N_PERIODS = 10
PERBAND = (0.5, 1.0)
MIN_POINT_CELLS = 5
ENDPOINTS = RS.ENDPOINTS
zp, bh = RS.zp, RS.bh


def spectral_axis(periods):
    """rs_core module-level frequency constants, computed from the given periods (EQUALW: trapezoid on ln f)."""
    f_order = np.argsort(1 / periods); f = (1 / periods)[f_order]
    trap = lambda x: np.r_[(x[1] - x[0]) / 2, (x[2:] - x[:-2]) / 2, (x[-1] - x[-2]) / 2]
    fx = np.log(f)
    w, high = trap(fx), fx >= (fx[0] + fx[-1]) / 2
    wh, wl = trap(fx[high]), trap(fx[~high])
    dlog = np.diff(np.log2(f))
    return dict(f_order=f_order, fx=fx, w=w, high=high, wh=wh, wl=wl, dlog=dlog)


def statistics(pa, pb, ax):
    """rs_core.statistics() with the frequency constants passed in."""
    fx, w, high, wh, wl, dlog = ax['fx'], ax['w'], ax['high'], ax['wh'], ax['wl'], ax['dlog']
    out = np.empty((len(ENDPOINTS), pa.shape[0]))
    with np.errstate(invalid="ignore", divide="ignore"):
        ends = []
        for p in (pa, pb):
            full, hp, lp = p @ w, p[:, high] @ wh, p[:, ~high] @ wl
            ok = full > 1e-20
            centroid = np.where(ok, (p @ (w * fx)) / full, np.nan)
            shape = logit(np.clip((centroid - fx[0]) / np.ptp(fx), 1e-6, 1 - 1e-6))
            hshape = logit(np.clip(np.where(ok, hp / full, np.nan), 1e-6, 1 - 1e-6))
            ends.append(np.stack([shape, hshape, np.log(np.where(full > 0, full, np.nan)), np.log(np.where(hp > 0, hp, np.nan)),
                                  np.log(np.where(lp > 0, lp, np.nan))]))
        na, nb = pa / pa.sum(1, keepdims=True), pb / pb.sum(1, keepdims=True)
        out[0] = (np.abs(np.cumsum(na - nb, axis=1)[:, :-1]) * dlog).sum(1)
        out[1:] = ends[0] - ends[1]                     # signed (case - control)
    return out


class RankSwap:
    """groups = [(rows, point, coord), (rows, point, coord)], case first (see generhythm.points)."""

    def __init__(self, groups, seed=SEED):
        self.RNG_SEED = seed
        t = [np.asarray(g[1]) for g in groups]
        self.coord = [np.asarray(g[2], float) for g in groups]
        self.K = [len(c) for c in self.coord]
        self.n = [len(g[0]) for g in groups]; self.N = sum(self.n); self.rows = np.concatenate([g[0] for g in groups])
        self.grp = np.r_[np.ones(self.n[0], bool), np.zeros(self.n[1], bool)]
        self.u_pos = np.concatenate([(np.argsort(np.argsort(tk, kind='stable'), kind='stable') + .5) / len(tk) for tk in t])
        self.t_sorted = [np.sort(tk) for tk in t]
        self.identity = [np.arange(self.n[0]), np.arange(self.n[0], self.N)]
        span = min(c[-1] - c[0] for c in self.coord)
        self.periods = np.geomspace(PERBAND[0] * span, PERBAND[1] * span, N_PERIODS)
        self.grid = [np.linspace(c[0], c[-1], N_GRID) for c in self.coord]
        self.weights = []
        for g in self.grid:
            W, _ = morlet_boundary_reliability(g, self.periods, "cmor2.0-1.0", minimum_coverage=.5); assert (W.sum(1) > 0).all()
            self.weights.append(W)
        self.ax = spectral_axis(self.periods)

    def layout(self, cols_by_group):
        """Point of each cell = the point held by group k's cell at the same rank position; every cell is kept."""
        out = []
        for k, cols in enumerate(cols_by_group):
            ts = self.t_sorted[k]
            assign = ts[np.minimum((self.u_pos[cols] * len(ts)).astype(int), len(ts) - 1)]
            if np.bincount(assign, minlength=self.K[k]).min() < MIN_POINT_CELLS: raise ValueError('a point with fewer than 5 cells')
            out.append((cols, assign, k))
        return out

    def shuffle(self, i):
        r = 0
        while True:
            perm = np.random.default_rng([self.RNG_SEED, 4242, i] if r == 0 else [self.RNG_SEED, 4242, i, r]).permutation(self.N)
            try: return self.layout([perm[:self.n[0]], perm[self.n[0]:]]), r
            except ValueError: r += 1

    def curves(self, Xg, cols, assign, k):
        """mean of log1p per point: features x points."""
        ind = sp.csr_matrix((np.ones(len(cols), np.float32), (assign, cols)), shape=(self.K[k], Xg.shape[0]))
        return (np.asarray((ind @ Xg).todense()) / np.bincount(assign, minlength=self.K[k]).astype(np.float32)[:, None]).T.astype(float)

    def power(self, Xg, cols, assign, k):
        coef = raw_cwt(self.curves(Xg, cols, assign, k), self.coord[k], self.grid[k], self.periods)
        W = self.weights[k]
        return ((np.abs(coef) ** 2 * W).sum(-1) / W.sum(-1))[:, self.ax['f_order']]

    def stat(self, Xg, lay):
        return statistics(self.power(Xg, *lay[0]), self.power(Xg, *lay[1]), self.ax)


def run(X, names, groups, draws=DRAWS, seed=SEED):
    """Observed statistics, RankSwap null, z / P / BH per endpoint. Returns (table, engine, redraws)."""
    rs = RankSwap(groups, seed=seed)
    Xg = sp.csr_matrix(X)[rs.rows].tocsr()
    obs = rs.stat(Xg, rs.layout(rs.identity))
    nulls = np.empty((draws,) + obs.shape, np.float32); red = 0
    for i in range(draws):
        lay, r = rs.shuffle(i); red += r; nulls[i] = rs.stat(Xg, lay)
    z, p = zp(obs, nulls)
    tb = pd.DataFrame(dict(gene=np.asarray(names)))
    for j, e in enumerate(ENDPOINTS):
        tb[f'{e}__observed'] = obs[j]; tb[f'{e}__z'] = z[j]; tb[f'{e}__p'] = p[j]; tb[f'{e}__bh'] = bh(p[j])
    return tb, rs, red


def wilcoxon(X, names, rows, is_case):
    """Scanpy Wilcoxon, case vs control, on the given rows (distinct cells / spots of the test) and ALL tested features; BH."""
    A = ad.AnnData(sp.csr_matrix(X)[rows].tocsr()); A.var_names = list(names)
    A.obs['group'] = pd.Categorical(np.where(is_case, 'case', 'ctrl'))
    sc.tl.rank_genes_groups(A, 'group', groups=['case'], reference='ctrl', method='wilcoxon', corr_method='benjamini-hochberg')
    return sc.get.rank_genes_groups_df(A, group='case')


def frequency_only(tb, endpoint, de, fdr=0.05):
    """Significant rhythm features (FDR < 0.05) that are not DE (Wilcoxon BH < 0.05), ranked by P then |z| (ranked() of the refs)."""
    D = set(tb.gene[tb[endpoint + '__bh'] < fdr]); E = set(de.loc[de.pvals_adj < fdr, 'names'].astype(str))
    t = tb.set_index('gene', drop=False).loc[sorted(D)].assign(_a=lambda d: d[endpoint + '__z'].abs())
    return [g for g in t.sort_values([endpoint + '__p', '_a'], ascending=[True, False]).gene if g not in E], D, E
