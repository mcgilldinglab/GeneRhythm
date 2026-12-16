"""RankSwap DRG engine (rs_core), pieces and most-cells path.

Core reference implementation for GeneRhythm."""
import numpy as np
import scipy.sparse as sp
from scipy.special import logit
from scipy.stats import norm
from .wavelet import raw_cwt, morlet_boundary_reliability


NPOINTS = 10; MINDONOR = 100
ENDPOINTS = ("wasserstein", "full_shape", "high_shape", "full_power", "high_power", "low_power")
GRID = np.linspace(0, 1, 10); PERIODS = np.geomspace(.5, 1., 10)     # 0-1 axis: shorter span 1 -> band 0.5-1 (PERBAND=0.5,1)


def pieces(ix, t):
    """count rule (v5/v6): 2-98% trim, cells sorted by pseudotime, 10 equal-count pieces; returns cells, piece number, rescaled piece centre per cell."""
    if len(ix) < 2: return None
    lo, hi = np.quantile(t[ix], [.02, .98]); ix = ix[(t[ix] >= lo) & (t[ix] <= hi)]; ix = ix[np.argsort(t[ix], kind='stable')]
    if len(ix) < MINDONOR: return None
    pc = np.array_split(ix, NPOINTS); cen = np.array([np.median(t[v]) for v in pc])
    if np.any(np.diff(cen) <= 0): return None
    rel = (cen - cen[0]) / (cen[-1] - cen[0]); b = np.repeat(np.arange(NPOINTS), [len(v) for v in pc])
    return ix, (b + .5) / NPOINTS, rel[b], NPOINTS


def most_cells_path(ix, ms, fpaths):
    """fx_lib.select() v22: the path with the most of the donor's cells, all cells on the path counted (ties -> lower id)."""
    best = None
    for p_ in sorted(fpaths):
        on = ix[np.isin(ms[ix], list(fpaths[p_]))]; key = (len(on), -p_)
        if best is None or key > best[0]: best = (key, p_, on)
    _, path, on = best
    return path, on


class RankSwap:
    """groups = [(rows, pos, rel), (rows, pos, rel)] (case first); rows = global feature-matrix rows, pos = (piece + .5) / 10, rel = rescaled centre."""

    def __init__(self, groups, seed):
        self.RNG_SEED = seed
        t = [g[1] for g in groups]; rc = [g[2] for g in groups]
        self.n = [len(g[0]) for g in groups]; self.N = sum(self.n); self.rows = np.concatenate([g[0] for g in groups]); self.t = np.concatenate(t)
        self.grp = np.r_[np.ones(self.n[0], bool), np.zeros(self.n[1], bool)]
        self.u_pos = np.concatenate([(np.argsort(np.argsort(tk, kind='stable'), kind='stable') + .5) / len(tk) for tk in t]); self.t_sorted = [np.sort(tk) for tk in t]
        self.identity = [np.arange(self.n[0]), np.arange(self.n[0], self.N)]
        self.edges = [np.linspace(0, 1, NPOINTS + 1) for _ in self.t_sorted]; rc = np.concatenate(rc); b_ = np.clip((self.t * NPOINTS).astype(int), 0, NPOINTS - 1)
        cu = np.array([rc[b_ == b].mean() for b in range(NPOINTS)])
        assert (np.diff(cu) > 0).all() and abs(cu[0]) < 1e-12 and abs(cu[-1] - 1) < 1e-12; self.coord = [cu, cu]

    def layout(self, cols_by_group):
        """the 10 positions (equal intervals of the relative position) of each group for the given cells: (cells, position index, coordinate 0-1); every cell is kept."""
        out = []
        for k, cols in enumerate(cols_by_group):
            ts = self.t_sorted[k]; tn = ts[np.minimum((self.u_pos[cols] * len(ts)).astype(int), len(ts) - 1)]
            e = self.edges[k]; assign = np.clip(np.searchsorted(e, tn, side='right') - 1, 0, NPOINTS - 1); centers = (e[1:] + e[:-1]) / 2
            if np.bincount(assign, minlength=NPOINTS).min() < 5: raise ValueError('a point with fewer than 5 cells')
            out.append((cols, assign, self.coord[k]))
        return out

    def shuffle(self, i):
        """shared shuffle i: rankswap label permutation; redrawn (sub-seed r) only if a group ends with fewer than 5 points."""
        r = 0
        while True:
            perm = np.random.default_rng([self.RNG_SEED, 4242, i] if r == 0 else [self.RNG_SEED, 4242, i, r]).permutation(self.N)
            try: return self.layout([perm[:self.n[0]], perm[self.n[0]:]]), r
            except ValueError: r += 1


f_order = np.argsort(1 / PERIODS); f = (1 / PERIODS)[f_order]
trap = lambda x: np.r_[(x[1] - x[0]) / 2, (x[2:] - x[:-2]) / 2, (x[-1] - x[-2]) / 2]
fx = np.log(f)                                   # EQUALW=1
w, high = trap(fx), fx >= (fx[0] + fx[-1]) / 2
wh, wl = trap(fx[high]), trap(fx[~high])
dlog = np.diff(np.log2(f))
WEIGHTS, _ = morlet_boundary_reliability(GRID, PERIODS, "cmor2.0-1.0", minimum_coverage=.5); assert (WEIGHTS.sum(1) > 0).all()


def power(Xg, cols, assign, centers):
    """mean of log1p per point (indicator @ expression / cells), raw_cwt, boundary-reliability weights; features x frequencies (ascending)."""
    ind = sp.csr_matrix((np.ones(len(cols), np.float32), (assign, cols)), shape=(NPOINTS, Xg.shape[0]))
    curves = (np.asarray((ind @ Xg).todense()) / np.bincount(assign, minlength=NPOINTS).astype(np.float32)[:, None]).T.astype(float)
    coef = raw_cwt(curves, centers, GRID, PERIODS)
    return ((np.abs(coef) ** 2 * WEIGHTS).sum(-1) / WEIGHTS.sum(-1))[:, f_order]


def statistics(pa, pb):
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


def stat(Xg, lay):
    return statistics(power(Xg, *lay[0]), power(Xg, *lay[1]))


def zp(observed, nulls):
    with np.errstate(invalid="ignore", divide="ignore"):
        mu, sd = np.nanmean(nulls, 0), np.nanstd(nulls, 0, ddof=1)
        z = (observed - mu) / sd
    ok = np.isfinite(observed) & np.isfinite(z)
    p = np.full(z.shape, np.nan)
    p[0][ok[0]] = norm.sf(z[0][ok[0]])                       # wasserstein: unsigned, upper tail
    p[1:][ok[1:]] = 2 * norm.sf(np.abs(z[1:][ok[1:]]))        # signed endpoints: two-sided
    return np.where(ok, z, np.nan), p


def bh(p):
    p = np.asarray(p, float); q = np.full(len(p), np.nan); ok = np.isfinite(p); n = ok.sum(); pp = p[ok]; o = np.argsort(pp)
    r = pp[o] * n / np.arange(1, n + 1); qq = np.empty(n); qq[o] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1]); q[ok] = qq; return q
