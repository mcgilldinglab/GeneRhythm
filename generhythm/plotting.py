"""Publication-style, single-panel matplotlib plotting helpers for GeneRhythm tutorials and workflows.

Each plotting function renders one clean, standalone figure matching the corresponding panel in the
GeneRhythm manuscript (Figures 2–6 and key supplementary panels):
  - Figure 2: ``plot_cell_umap`` (2A/2F), ``plot_trajectory_umap`` & ``plot_gene_umap`` (2B/2G),
              ``plot_cluster_time_freq`` (2C/2H), ``plot_cluster_scalogram`` (2D/2I),
              ``plot_musescore_score`` (2E/2J), ``plot_two_path_enrichment`` (2K/2L)
  - Figure 3: ``plot_benchmark_metric`` (3A CH, 3B DB, 3C Co-expression Z boxplots),
              ``plot_sim_curves`` (3D ROC/PR/MCC curves)
  - Figure 4: ``plot_rhythm_vs_expr_heatmap`` (4A/4F), ``plot_case_control_scalogram`` (4B/4G),
              ``plot_overlap_venn`` (4C/4H), ``plot_enrichment_bars`` (4D/4I),
              ``plot_musescore_score`` (4E/4J), ``plot_external_concordance`` (S9)
  - Figure 5: ``plot_spatial_trajectories`` (5A), ``plot_rhythm_vs_expr_heatmap`` (5B/5G),
              ``plot_overlap_venn`` (5C/5I), ``plot_case_control_scalogram`` (5D/5J),
              ``plot_musescore_score`` (5E/5K), ``plot_enrichment_bars`` (5F/5L),
              ``plot_primed_genes`` (5H/S10)
  - Figure 6: ``plot_perturbation_ranking`` (6B/6D), ``plot_perturbation_overlap`` (6C/6E),
              ``plot_survival_km`` (6F), ``plot_survival_forest`` (S12),
              ``plot_drug_perturbation`` & ``plot_pathway_perturbation`` (6G),
              ``plot_enrichment_bars`` (6H–6K)
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.cm as mcm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.interpolate import PchipInterpolator
from sklearn.cluster import KMeans

from .core.features import GRID, PERIODS
from .core.wavelet import morlet_boundary_reliability, raw_cwt

BLUE = '#2B6CB0'
ORANGE = '#DD6B20'
GREEN = '#2F855A'
RED = '#C53030'
GRAY = '#718096'
PURPLE = '#6E0887'
TEAL = '#2C7A7B'
PATHWAY_BLUE = '#79B7DF'
PATHWAY_BROWN = '#D49358'
PATHWAY_TEAL = '#88C8CA'
PATHWAY_PEACH = '#E5A26E'
BEIGE = '#E9DED6'
BAND_COLORS = {'high': '#755C9F', 'mid': '#2DA078', 'low': '#CD555A'}
METHOD_ORDER = ['GeneRhythm', 'scNET', 'scSTEM', 'JTK_CYCLE', 'MetaCycle', 'Oscope', 'WGCNA']
METHOD_COLORS = {
    'GeneRhythm': '#613a00',
    'scNET': '#bc5e00',
    'scSTEM': '#ff9212',
    'JTK_CYCLE': '#ffda5b',
    'MetaCycle': '#d8e76c',
    'Oscope': '#b4d05a',
    'WGCNA': '#90ba48',
}
METHOD_TEXT_COLORS = {
    'GeneRhythm': '#613a00',
    'scNET': '#bc5e00',
    'scSTEM': '#ff9212',
    'JTK_CYCLE': '#8a7a00',
    'MetaCycle': '#7f8f1a',
    'Oscope': '#6f8f2a',
    'WGCNA': '#5d8a2c',
}


def _tint(hex_: str, alpha: float = 0.35) -> str:
    rgb = alpha * np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)]) + (1.0 - alpha) * 255.0
    return '#%02x%02x%02x' % tuple(int(round(v)) for v in rgb)


def _stars(p: float) -> str:
    if not np.isfinite(p):
        return 'n.s.'
    return '****' if p < 1e-4 else '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'


def _cap_first(s: str) -> str:
    s = str(s).strip()
    return (s[0].upper() + s[1:]) if s else s


def _style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=8.5)


def _finish(fig, out_path=None):
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    return fig


def _robust_lim(U: np.ndarray, qlo: float = 0.3, qhi: float = 99.7, pad: float = 0.07):
    lo = np.percentile(U, qlo, axis=0)
    hi = np.percentile(U, qhi, axis=0)
    sp = np.maximum(hi - lo, 1e-6)
    return (lo[0] - pad * sp[0], hi[0] + pad * sp[0]), (lo[1] - pad * sp[1], hi[1] + pad * sp[1])


def _add_band_strip(ax, y_lo: float, y_hi: float, x_right: float, width: float):
    """Add manuscript Purple (High) / Green (Mid) / Red (Low) vertical frequency-band bar to the right of a scalogram."""
    span = y_hi - y_lo
    t1, t2 = y_lo + span / 3.0, y_lo + 2.0 * span / 3.0
    for ya, yb, col in [(y_lo, t1, BAND_COLORS['high']), (t1, t2, BAND_COLORS['mid']), (t2, y_hi, BAND_COLORS['low'])]:
        ax.add_patch(Rectangle((x_right, ya), width, yb - ya, fc=col, ec='none', clip_on=False, zorder=6))


# ==============================================================================
# High-level helpers computing inputs for Figure 2 / Figure 4 / Figure 5 panels
# ==============================================================================
def compute_cell_and_gene_umaps(
    D: dict,
    out_dir: str | Path,
    seed: int = 47,
    cell_type_col: str = 'cell_type',
    time_col: str = 'time',
) -> dict:
    """Compute Cell UMAP, trajectory coordinates, and Gene UMAP directly from a loaded dataset ``D`` and ``out_dir``."""
    import anndata as ad
    import scanpy as sc
    import umap

    out = Path(out_dir)
    obs = D['obs'].copy()
    adata = ad.AnnData(X=D['X'].copy(), obs=obs)
    if not D.get('is_log', False):
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=min(50, adata.n_vars - 1, adata.n_obs - 1))
    sc.pp.neighbors(adata, n_neighbors=15)
    sc.tl.umap(adata, random_state=42)
    cell_umap = np.asarray(adata.obsm['X_umap'], float)

    cell_types = obs[cell_type_col].astype(str).to_numpy() if cell_type_col in obs.columns else np.full(len(obs), 'Cell', dtype=object)
    traj_time = pd.to_numeric(obs[time_col], errors='coerce').fillna(0.0).to_numpy(float) if time_col in obs.columns else np.linspace(0.0, 1.0, len(obs))
    on_path = np.ones(len(obs), dtype=bool)
    traj_npz = out / 'trajectory_cells.npz'
    monocle_tsv = out / 'work/groups/all/trajectory/cell_monocle.tsv'
    if traj_npz.exists():
        tz = np.load(traj_npz, allow_pickle=True)
        prows = np.asarray(tz['rows'], int)
        pbins = np.asarray(tz['bins'], int)
        ptimes = np.asarray(tz['times'], float)
        on_path = np.zeros(len(obs), dtype=bool)
        valid = (prows >= 0) & (prows < len(obs))
        on_path[prows[valid]] = True
        if time_col not in obs.columns and len(ptimes):
            traj_time = np.zeros(len(obs), dtype=float)
            traj_time[prows[valid]] = ptimes[np.clip(pbins[valid], 0, len(ptimes) - 1)]
    elif monocle_tsv.exists():
        cm = pd.read_csv(monocle_tsv, sep='\t')
        if 'cell_id' in cm.columns and 'pseudotime' in cm.columns:
            id_to_row = pd.Series(np.arange(len(obs)), index=obs.index.astype(str))
            sel = cm['selected'].astype(bool) if 'selected' in cm.columns else np.ones(len(cm), bool)
            cm = cm[sel]
            hits = cm['cell_id'].astype(str).isin(id_to_row.index)
            rows_m = id_to_row.loc[cm.loc[hits, 'cell_id'].astype(str)].to_numpy(int)
            pt_m = pd.to_numeric(cm.loc[hits, 'pseudotime'], errors='coerce').to_numpy(float)
            ok_m = np.isfinite(pt_m)
            on_path = np.zeros(len(obs), dtype=bool)
            on_path[rows_m[ok_m]] = True
            traj_time = np.zeros(len(obs), dtype=float)
            if ok_m.any():
                pmin, pmax = float(pt_m[ok_m].min()), float(pt_m[ok_m].max())
                traj_time[rows_m[ok_m]] = (pt_m[ok_m] - pmin) / max(pmax - pmin, 1e-12)

    nat = np.load(out / f'models/seed_{int(seed)}/native.npy')
    if nat.ndim == 3:
        nat = nat[0]
    z = (nat - nat.mean(axis=0, keepdims=True)) / np.maximum(nat.std(axis=0, keepdims=True), 1e-8)
    gene_umap = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(z)
    labels = np.load(out / f'models/seed_{int(seed)}/leiden_labels.npy').astype(int)
    return dict(
        cell_umap=cell_umap,
        cell_types=cell_types,
        on_path=on_path,
        traj_time=traj_time,
        gene_umap=gene_umap,
        labels=labels,
    )


def compute_drg_showcase(
    D: dict,
    out_dir: str | Path,
    endpoint: str,
    showcase_feature: str,
    time_type: str = 'pseudotime',
    workdir: str | Path | None = None,
    top_n: int = 20,
) -> dict:
    """Compute top-20 frequency-only heatmap matrices, paired showcase scalograms, and three-band sonification
    directly from a loaded dataset ``D`` and completed DRG output directory ``out_dir``."""
    import scipy.sparse as sp
    from . import pipelines as PL, points as PT, sonification as SN

    out = Path(out_dir)
    tab = pd.read_csv(out / 'per_feature__main.tsv', sep='\t')
    deg = pd.read_csv(out / 'DE_wilcoxon.tsv', sep='\t')
    drg = tab[tab[endpoint + '__bh'] < 0.05].assign(_az=lambda d: d[endpoint + '__z'].abs()).sort_values(
        [endpoint + '__p', '_az'], ascending=[True, False]
    )
    de_set = set(deg.loc[deg['pvals_adj'] < 0.05, 'names'].astype(str))
    only = [g for g in drg['gene'].astype(str) if g not in de_set]
    dir_ = drg.set_index('gene')[endpoint + '__observed'].to_dict()
    top_feats = sorted(only[:top_n], key=lambda g: 0 if dir_[g] > 0 else 1)

    X, names, _ = PL.features_for(D)
    obs = D['obs']
    if time_type == 'realtime':
        rc = PL.realtime_cells(obs)
        is_case = obs['group'].eq('case').to_numpy()
        t = obs['time'].to_numpy(float)
        raw_grps = [PT.realtime_group(rc[is_case[rc]], t[rc[is_case[rc]]]),
                    PT.realtime_group(rc[~is_case[rc]], t[rc[~is_case[rc]]])]
    elif time_type == 'spatial':
        raw_grps = [PT.spatial_group(D['xy'], D['paths'][k]['start'], D['paths'][k]['end'], D['eligible'][k])
                    for k in ('Cross', 'Intra')]
    else:
        wdir = Path(workdir) if workdir is not None else out / 'work'
        ids = obs.index.astype(str).to_numpy()
        row_of = pd.Series(np.arange(len(obs)), index=ids)
        donor = obs['donor'].astype(str).to_numpy()
        raw_grps = PT.pooled_pieces([
            PT.pseudotime_group(wdir / f'groups/{g}/trajectory', row_of, donor, D.get('donor_key'))[0]
            for g in ('case', 'control')
        ])

    groups = [dict(rows=r, assign=a, centers=c, span=float(np.ptp(c))) for r, a, c in raw_grps]
    gi = {str(g): i for i, g in enumerate(names)}
    idx = [gi[g] for g in top_feats]
    short = min(g['span'] for g in groups)
    per = np.geomspace(0.5 * short, 1.0 * short, 10)

    r_blocks, e_blocks = [], []
    for g in groups:
        e = X[g['rows']][:, idx].tocsr()
        ind = sp.csr_matrix(
            (np.ones(len(g['assign']), np.float32), (g['assign'], np.arange(len(g['assign'])))),
            shape=(len(g['centers']), len(g['assign'])),
        )
        nb = np.bincount(g['assign'], minlength=len(g['centers'])).astype(np.float32)
        curves = (np.asarray((ind @ e).todense()) / nb[:, None]).T.astype(float)
        grid = np.linspace(g['centers'][0], g['centers'][-1], 10)
        Rw, _ = morlet_boundary_reliability(GRID, per / g['span'], 'cmor2.0-1.0', minimum_coverage=0.5)
        coef = raw_cwt(curves, g['centers'], grid, per)
        pw = (np.abs(coef) ** 2 * Rw[None]).sum(-1) / np.maximum(Rw.sum(-1)[None], 1e-12)
        r_blocks.append(pw[:, ::-1].T)
        gcurve = np.clip(PchipInterpolator(g['centers'], curves, axis=-1)(grid), 0.0, None)
        e_blocks.append(gcurve.T)

    ridx = gi[str(showcase_feature)]
    gc_dense = np.linspace(0.0, 1.0, 64)
    scals, grid_curves = [], []
    for g in groups:
        e = X[g['rows']][:, [ridx]].tocsr()
        ind = sp.csr_matrix(
            (np.ones(len(g['assign']), np.float32), (g['assign'], np.arange(len(g['assign'])))),
            shape=(len(g['centers']), len(g['assign'])),
        )
        nb = np.bincount(g['assign'], minlength=len(g['centers'])).astype(np.float32)
        curve = (np.asarray((ind @ e).todense()) / nb[:, None]).T.astype(float)
        grid = np.linspace(g['centers'][0], g['centers'][-1], 10)
        Rw, _ = morlet_boundary_reliability(GRID, per / g['span'], 'cmor2.0-1.0', minimum_coverage=0.5)
        coef = raw_cwt(curve, g['centers'], grid, per)[0]
        scals.append(np.clip(PchipInterpolator(GRID, np.abs(coef) ** 2 * Rw, axis=-1)(gc_dense), 0.0, None))
        grid_curves.append(PchipInterpolator(g['centers'], curve, axis=-1)(grid)[0])

    son = SN.sonify_pair(grid_curves, [GRID, GRID], [per / g['span'] for g in groups])
    return dict(
        top_features=top_feats,
        rhythm_mat=np.vstack(r_blocks),
        expr_mat=np.vstack(e_blocks),
        n_case_expr=len(e_blocks[0]),
        scal_case=scals[0],
        scal_ctl=scals[1],
        periods=per / np.mean([g['span'] for g in groups]),
        sonification=son,
    )


# ==============================================================================
# Figure 2: Single-panel Cell UMAP, Trajectory UMAP, Gene UMAP, Time/Freq, Scalogram, MuseScore, Enrichment
# ==============================================================================
def plot_cell_umap(
    cell_umap: np.ndarray,
    cell_types: np.ndarray,
    title: str = 'Cell UMAP',
    out_path: str | Path | None = None,
):
    """Standalone Cell UMAP colored by major cell type (Figures 2A & 2F)."""
    U = np.asarray(cell_umap, float)
    ct = np.asarray(cell_types, str)
    o = np.random.default_rng(0).permutation(len(U))
    xl, yl = _robust_lim(U, 0.2, 99.8, 0.06)

    counts = pd.Series(ct).value_counts()
    order = [c for c in counts.index if c != 'Other'] + (['Other'] if 'Other' in counts.index else [])
    pal = ['#3A7DC9', '#E04F5F', '#00A884', '#E8A200', '#6A4CE2', '#E07A5F', '#B5B5B5', '#4FD1C5']
    cmap_ct = {c: ('#B5B5B5' if c == 'Other' else pal[i % len(pal)]) for i, c in enumerate(order)}
    cols_c = np.array([cmap_ct[s] for s in ct])

    fig, ax = plt.subplots(figsize=(5.0, 4.4), constrained_layout=True)
    pt_s = 1.4 if len(U) > 30000 else 2.6
    ax.scatter(U[o, 0], U[o, 1], s=pt_s, c=cols_c[o], lw=0, rasterized=True)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
    ax.set_title(title, fontsize=10.2, weight='bold')
    handles = [Line2D([], [], marker='o', ls='', ms=5.0, mfc=cmap_ct[c], mec='none', label=c) for c in order[:8]]
    ax.legend(handles=handles, loc='lower left', frameon=True, facecolor='white', framealpha=0.9,
              edgecolor='none', fontsize=7.6, handletextpad=0.3, labelspacing=0.22)
    return _finish(fig, out_path)


def plot_trajectory_umap(
    cell_umap: np.ndarray,
    on_path: np.ndarray,
    traj_time: np.ndarray,
    time_label: str = 'Sampling day',
    title: str = 'Dominant Trajectory on Cell UMAP',
    out_path: str | Path | None = None,
):
    """Standalone Cell UMAP highlighting cells along the dominant trajectory (Figures 2B & 2G, left)."""
    U = np.asarray(cell_umap, float)
    onp = np.asarray(on_path, bool)
    tt = np.asarray(traj_time, float)
    o = np.random.default_rng(0).permutation(len(U))
    xl, yl = _robust_lim(U, 0.2, 99.8, 0.06)

    fig, ax = plt.subplots(figsize=(5.3, 4.4), constrained_layout=True)
    pt_s = 1.4 if len(U) > 30000 else 2.6
    ax.scatter(U[~onp, 0], U[~onp, 1], s=pt_s, c='#DCDCDC', lw=0, rasterized=True)
    o2 = o[onp[o]]
    sc = ax.scatter(U[o2, 0], U[o2, 1], s=pt_s * 1.9, c=tt[o2], cmap='viridis', lw=0, rasterized=True)
    ax.set_xlim(xl); ax.set_ylim(yl)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
    ax.set_title(title, fontsize=10.2, weight='bold')
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.025)
    cb.set_label(time_label, fontsize=8.8)
    cb.ax.tick_params(labelsize=8.0)
    return _finish(fig, out_path)


def plot_gene_umap(
    gene_umap: np.ndarray,
    gene_labels: np.ndarray,
    target_cluster: int,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Gene UMAP colored by rhythmic gene cluster with ``target_cluster`` framed in red (Figures 2B & 2G, right)."""
    Ug = np.asarray(gene_umap, float)
    lab = np.asarray(gene_labels, int)
    cm = plt.get_cmap('tab20')
    gcols = [cm(i % 20) for i in list(range(0, 20, 2)) + list(range(1, 20, 2))]
    k = int(lab.max()) + 1

    med_g = np.median(Ug, axis=0)
    dist_g = np.linalg.norm(Ug - med_g, axis=1)
    mad_g = max(float(np.median(np.abs(dist_g - np.median(dist_g)))), 1e-6)
    cl_med_d = np.array([float(np.linalg.norm(np.median(Ug[lab == c], 0) - med_g)) if (lab == c).any() else 1e9 for c in range(k)])
    keep_cl = cl_med_d <= (np.median(dist_g) + 4.5 * mad_g)
    keep_cl[int(target_cluster)] = True
    main_mask = keep_cl[lab]
    xlg, ylg = _robust_lim(Ug[main_mask] if main_mask.sum() > 100 else Ug, 0.3, 99.7, 0.08)

    fig, ax = plt.subplots(figsize=(5.0, 4.4), constrained_layout=True)
    ax.scatter(Ug[:, 0], Ug[:, 1], s=5.5, c=[gcols[i % 20] for i in lab], lw=0, rasterized=True)
    ax.set_xlim(xlg); ax.set_ylim(ylg)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel('UMAP 1', fontsize=9); ax.set_ylabel('UMAP 2', fontsize=9)
    ax.set_title(title or f'Gene UMAP ({k} rhythmic clusters; Cluster {target_cluster} framed)', fontsize=10.0, weight='bold')
    for c in range(k):
        if not keep_cl[c] or not (lab == c).any():
            continue
        m = np.median(Ug[lab == c], 0)
        if xlg[0] <= m[0] <= xlg[1] and ylg[0] <= m[1] <= ylg[1]:
            ax.text(m[0], m[1], str(c), fontsize=8.2 if c != target_cluster else 9.6, weight='bold',
                    ha='center', va='center', color='#111111',
                    bbox=dict(boxstyle='round,pad=0.14', fc='white', ec='none', alpha=0.76))

    P = Ug[lab == int(target_cluster)]
    mc = np.median(P, axis=0)
    xsp, ysp = xlg[1] - xlg[0], ylg[1] - ylg[0]
    hx = np.clip(float(np.percentile(np.abs(P[:, 0] - mc[0]), 70)), 0.07 * xsp, 0.18 * xsp)
    hy = np.clip(float(np.percentile(np.abs(P[:, 1] - mc[1]), 70)), 0.09 * ysp, 0.18 * ysp)
    ax.add_patch(Rectangle((mc[0] - hx, mc[1] - hy), 2 * hx, 2 * hy, fc='none', ec=RED, lw=2.0, zorder=8))
    return _finish(fig, out_path)


def subcluster_module(
    X_curve: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray,
    cluster_id: int,
    grid: np.ndarray | None = None,
    periods: np.ndarray | None = None,
    reliability: np.ndarray | None = None,
) -> dict:
    """Split a rhythmic gene cluster into two temporal sub-profiles (Path 1 and Path 2)
    and compute the exact Figure 2 time-domain (log2 fold change) and frequency-domain statistics."""
    xe = np.asarray(X_curve, float)
    t_u = np.asarray(times, float)
    lab = np.asarray(labels, int)
    g = GRID if grid is None else np.asarray(grid, float)
    per = PERIODS if periods is None else np.asarray(periods, float)
    if reliability is None:
        rel, _ = morlet_boundary_reliability(g, per, 'cmor2.0-1.0', minimum_coverage=0.5)
    else:
        rel = np.asarray(reliability, float)

    coef = raw_cwt(xe[None], t_u, g, per)[0]
    power = np.abs(coef) ** 2
    s_sp = (power * rel[None]).sum(2) / np.maximum(rel.sum(1)[None], 1e-12)
    tot = s_sp.sum(1)
    spec = s_sp / np.maximum(tot[:, None], 1e-300)
    ok = (np.array([len(np.unique(np.round(r, 10))) for r in xe]) >= 2) & (tot > 0) & (xe.std(1) > 0)

    tb = np.maximum(PchipInterpolator(t_u, xe, axis=1)(g), 0.0)
    idx = np.flatnonzero((lab == int(cluster_id)) & ok)
    M = tb[idx]
    Z = (M - M.mean(axis=1, keepdims=True)) / np.maximum(M.std(axis=1, keepdims=True), 1e-12)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Z).labels_
    n0, n1 = int((km == 0).sum()), int((km == 1).sum())
    first = 0 if (n0 > n1 or (n0 == n1 and km[0] == 0)) else 1
    sb = np.where(km == first, 1, 2)
    i1, i2 = idx[sb == 1], idx[sb == 2]

    lfc = (xe[idx] - xe[idx, 0:1]) / np.log(2.0)
    m1_lfc, m2_lfc = lfc[sb == 1].mean(0), lfc[sb == 2].mean(0)
    se1_lfc = lfc[sb == 1].std(0) / np.sqrt(max(len(i1), 1))
    se2_lfc = lfc[sb == 2].std(0) / np.sqrt(max(len(i2), 1))
    r_lfc = float(np.corrcoef(m1_lfc, m2_lfc)[0, 1])

    sp1, sp2 = spec[i1].mean(0), spec[i2].mean(0)
    r_freq = float(np.corrcoef(sp1, sp2)[0, 1])

    gp = power[idx] * rel[None]
    gp = gp / np.maximum(gp.sum((1, 2), keepdims=True), 1e-300)
    pw_mean = np.stack([gp[sb == 1].mean(0), gp[sb == 2].mean(0)])

    return dict(
        idx=idx,
        path1_idx=i1,
        path2_idx=i2,
        m1_lfc=m1_lfc,
        m2_lfc=m2_lfc,
        se1_lfc=se1_lfc,
        se2_lfc=se2_lfc,
        r_lfc=r_lfc,
        sp1=sp1,
        sp2=sp2,
        r_freq=r_freq,
        power_mean=pw_mean,
        grid=g,
        periods=per,
    )


def plot_cluster_time_freq(
    X_curve: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray,
    cluster_id: int,
    is_realtime: bool = False,
    grid: np.ndarray | None = None,
    periods: np.ndarray | None = None,
    reliability: np.ndarray | None = None,
    native_times: np.ndarray | None = None,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 2C / 2H panel: divergent time-domain log2 FC (left) vs. convergent frequency-domain power spectrum (right)."""
    res = subcluster_module(X_curve, times, labels, cluster_id, grid=grid, periods=periods, reliability=reliability)
    tx = np.asarray(times if native_times is None else native_times, float)
    span = float(tx[-1] - tx[0]) if (is_realtime and native_times is not None) else 1.0
    pshow = res['periods'] * span
    freqs = 1.0 / pshow
    ord_f = np.argsort(freqs)

    c_p1, c_p2 = ('#E86A6C', '#46BDC6') if is_realtime else ('#5FB865', '#C2A83E')
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), constrained_layout=True)

    ax = axes[0]
    tx_hi = np.linspace(tx[0], tx[-1], 120)
    ax.plot(tx_hi, PchipInterpolator(tx, res['m1_lfc'])(tx_hi), '-', color=c_p1, lw=2.0)
    ax.plot(tx, res['m1_lfc'], 'o', color=c_p1, ms=4.5, label=f"Path 1 (n={len(res['path1_idx'])})")
    ax.fill_between(tx, res['m1_lfc'] - res['se1_lfc'], res['m1_lfc'] + res['se1_lfc'], color=c_p1, alpha=0.15)
    ax.plot(tx_hi, PchipInterpolator(tx, res['m2_lfc'])(tx_hi), '-', color=c_p2, lw=2.0)
    ax.plot(tx, res['m2_lfc'], 's', color=c_p2, ms=4.5, label=f"Path 2 (n={len(res['path2_idx'])})")
    ax.fill_between(tx, res['m2_lfc'] - res['se2_lfc'], res['m2_lfc'] + res['se2_lfc'], color=c_p2, alpha=0.15)
    ax.axhline(0.0, ls=':', color=GRAY, lw=0.75)
    ax.set_xlabel('Time (Day)' if (is_realtime and native_times is not None) else ('Sampling time' if is_realtime else 'Pseudotime'), fontsize=9)
    ax.set_ylabel(r'$\log_2$ fold change', fontsize=9)
    ax.set_title(f"Time domain (Pearson r = {res['r_lfc']:.4f})", fontsize=9.8, weight='bold')
    ax.legend(frameon=False, fontsize=8.2)
    _style_ax(ax)

    ax = axes[1]
    ax.plot(freqs[ord_f], res['sp1'][ord_f], '-o', color=c_p1, lw=2.0, ms=4.5, label='Path 1')
    ax.plot(freqs[ord_f], res['sp2'][ord_f], '-s', color=c_p2, lw=2.0, ms=4.5, label='Path 2')
    ax.set_xlabel('Frequency (cycles / day)' if (is_realtime and native_times is not None) else 'Frequency (1 / period)', fontsize=9)
    ax.set_ylabel('Normalized wavelet power', fontsize=9)
    ax.set_title(f"Frequency domain (Pearson r = {res['r_freq']:.4f})", fontsize=9.8, weight='bold')
    ax.legend(frameon=False, fontsize=8.2)
    _style_ax(ax)

    if title:
        fig.suptitle(title, fontsize=10.8, weight='bold')
    return _finish(fig, out_path)


def plot_cluster_scalogram(
    X_curve: np.ndarray,
    times: np.ndarray,
    labels: np.ndarray,
    cluster_id: int,
    is_realtime: bool = False,
    grid: np.ndarray | None = None,
    periods: np.ndarray | None = None,
    reliability: np.ndarray | None = None,
    native_times: np.ndarray | None = None,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 2D / 2I panel: Path 1 wavelet scalogram with manuscript Purple/Green/Red frequency-band strip."""
    res = subcluster_module(X_curve, times, labels, cluster_id, grid=grid, periods=periods, reliability=reliability)
    tx = np.asarray(times if native_times is None else native_times, float)
    span = float(tx[-1] - tx[0]) if (is_realtime and native_times is not None) else 1.0
    gshow = tx[0] + res['grid'] * span if (is_realtime and native_times is not None) else res['grid']
    pshow = res['periods'] * span

    scal = res['power_mean'][0]
    g_dense = np.linspace(gshow[0], gshow[-1], 64)
    scal_d = np.clip(PchipInterpolator(gshow, scal, axis=-1)(g_dense), 0.0, None)
    top = max(float(scal_d.max()), 1e-12)
    lg = np.clip(np.log10(np.maximum(scal_d, top * 1e-4) / top), -4.0, 0.0)

    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    im = ax.contourf(g_dense, pshow, lg, levels=np.linspace(-4.0, 0.0, 17), cmap='seismic')
    ax.invert_yaxis()
    x_span = float(g_dense[-1] - g_dense[0])
    _add_band_strip(ax, float(pshow.min()), float(pshow.max()), float(g_dense[-1]) + 0.015 * x_span, 0.032 * x_span)
    ax.set_xlabel('Time (Day)' if (is_realtime and native_times is not None) else ('Sampling time' if is_realtime else 'Pseudotime'), fontsize=9)
    ax.set_ylabel('1 / Frequency (days)' if (is_realtime and native_times is not None) else '1 / Frequency (period)', fontsize=9)
    ax.set_title(title or f'Cluster {cluster_id} Path 1 Rhythmic Scalogram', fontsize=10.0, weight='bold')
    cb = fig.colorbar(im, ax=ax, ticks=[-4, -3, -2, -1, 0], pad=0.075, fraction=0.045)
    cb.set_ticklabels(['1e-4', '1e-3', '0.01', '0.1', '1'])
    cb.set_label('Relative power', fontsize=8.4)
    cb.ax.tick_params(labelsize=7.8)
    return _finish(fig, out_path)


def _crop_musescore_png(png_path: str | Path, pad: int = 8):
    from PIL import Image, ImageOps
    im = Image.open(png_path).convert('L')
    bbox = ImageOps.invert(im).getbbox()
    if bbox is None:
        return im
    l, t, r, b = bbox
    return im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height)))


def _detect_staff_centers(im) -> list[int]:
    a = np.asarray(im) < 128
    rows = np.flatnonzero(a.mean(1) > 0.45)
    groups: list[list[int]] = []
    for r in rows:
        if groups and r - groups[-1][-1] <= max(3, im.height // 120):
            groups[-1].append(int(r))
        else:
            groups.append([int(r)])
    lines = [int(np.mean(g)) for g in groups]
    staves = [lines[i:i + 5] for i in range(0, len(lines) - len(lines) % 5, 5)]
    if len(staves) >= 3:
        return [staves[0][2], staves[1][2], staves[2][2]]
    return [int(im.height * f) for f in (0.18, 0.50, 0.82)]


def plot_musescore_score(
    score_paths: list[str | Path] | str | Path,
    labels: list[str] | None = None,
    title: str | None = None,
    out_path: str | Path | None = None,
    musescore_bin: str | None = None,
):
    """Display MuseScore-engraved three-band sheet music with manuscript High / Mid / Low band indicators (Figures 2E, 2J, 4E, 4J, 5E, 5K)."""
    from . import sonification as SN

    if isinstance(score_paths, (str, Path)):
        score_paths = [score_paths]
    png_paths: list[Path] = []
    for sp_ in score_paths:
        p = Path(sp_)
        if p.suffix.lower() in {'.musicxml', '.xml'}:
            rendered = SN.render_musicxml_with_musescore(p, p.with_suffix('.png'), musescore_bin=musescore_bin)
            if rendered is None or not Path(rendered).exists():
                raise RuntimeError(
                    'MuseScore CLI not found. Install MuseScore 4 (e.g., `sudo apt install musescore`, '
                    '`brew install --cask musescore`, or set `MUSESCORE_BIN=/path/to/mscore`) to engrave MusicXML.'
                )
            png_paths.append(Path(rendered))
        else:
            png_paths.append(p)

    n = len(png_paths)
    if labels is None:
        labels = [p.stem for p in png_paths]

    imgs = [_crop_musescore_png(p, pad=10) for p in png_paths]
    fig, axes = plt.subplots(n, 1, figsize=(10.2, 2.55 * n + 0.35), constrained_layout=True)
    if n == 1:
        axes = [axes]

    band_specs = [('High', BAND_COLORS['high']), ('Mid', BAND_COLORS['mid']), ('Low', BAND_COLORS['low'])]
    for ax, im, lbl in zip(axes, imgs, labels):
        mw, mh = im.size
        ax.imshow(np.asarray(im), cmap='gray', vmin=0, vmax=255, interpolation='lanczos', extent=[0, mw, mh, 0])
        cs = _detect_staff_centers(im)
        bar_h = min(0.24 * mh, 0.72 * min(np.diff(cs))) if len(cs) >= 2 else 0.18 * mh
        bar_w = 0.018 * mw
        gap = 0.012 * mw
        for cy, (blbl, bcol) in zip(cs[:3], band_specs):
            ax.add_patch(Rectangle((-gap - bar_w, cy - bar_h / 2), bar_w, bar_h, fc=bcol, ec='none', clip_on=False))
            ax.text(-gap - bar_w - 0.012 * mw, cy, blbl, fontsize=8.8, weight='bold', color=bcol,
                    ha='right', va='center', clip_on=False)
        ax.set_xlim(-0.095 * mw, mw * 1.005)
        ax.set_ylim(mh, 0)
        ax.axis('off')
        ax.set_title(lbl, fontsize=9.8, weight='bold', loc='left', pad=4)

    if title:
        fig.suptitle(title, fontsize=10.8, weight='bold')
    return _finish(fig, out_path)


def _draw_compact_pathway_panel(
    terms: list[str],
    vals: np.ndarray,
    groups: list[str],
    pal_solid: dict[str, str],
    show_group_labels: bool = False,
    cutoff_label: str = 'FDR = 0.05',
    xlabel: str = r'$-\log_{10}(\mathrm{FDR})$',
    title: str = 'Pathways & GOs',
    wrap_chars: int = 58,
    out_path: str | Path | None = None,
):
    """Draw manuscript-style compact pathway/GO bar chart: solid rounded bars, left color pillar,
    in-bar left-aligned wrapped text, and overshooting dashed FDR/FWER = 0.05 cutoff."""
    wrapped = ['\n'.join(textwrap.wrap(_cap_first(t), width=wrap_chars)) or _cap_first(t) for t in terms]
    n_lines = [w.count('\n') + 1 for w in wrapped]
    bar_h = [1.0 + 0.56 * (nl - 1) for nl in n_lines]

    # Plot bottom-to-top so first item sits at the top (matching manuscript R script)
    n_rows = len(terms)
    rev_idx = list(range(n_rows - 1, -1, -1))
    bar_gap = 0.24
    y_cur = 0.45
    ymins, ymaxs, ymids = [0.0] * n_rows, [0.0] * n_rows, [0.0] * n_rows
    for pos, idx in enumerate(rev_idx):
        if pos > 0:
            prev_idx = rev_idx[pos - 1]
            g_add = bar_gap * 1.65 if groups[idx] != groups[prev_idx] else bar_gap
            y_cur += g_add
        ymins[idx] = y_cur
        ymaxs[idx] = y_cur + bar_h[idx]
        ymids[idx] = 0.5 * (ymins[idx] + ymaxs[idx])
        y_cur = ymaxs[idx]

    y_top_max = max(ymaxs) if ymaxs else 1.0
    cut_strip = 1.25
    y_lim_top = y_top_max + 0.14 + cut_strip
    xaxis_max = max(float(np.max(vals)) if len(vals) else 1.6, 1.6) * 1.08

    if show_group_labels:
        w_unit = xaxis_max * 0.062
        x_pill_min, x_pill_max = -1.04 * w_unit, -0.16 * w_unit
        x_lim_min = x_pill_min - 0.08 * w_unit
    else:
        w_unit = xaxis_max * 0.024
        x_pill_min, x_pill_max = -1.05 * w_unit, -0.22 * w_unit
        x_lim_min = x_pill_min - 0.14 * w_unit

    fig_h = max(3.3, 0.255 * y_lim_top + 0.95)
    fig, ax = plt.subplots(figsize=(6.8, fig_h), constrained_layout=True)

    # 1. Rounded solid bars (NO black edge) + in-bar left-aligned black labels
    rx = xaxis_max * 0.008
    for i in range(n_rows):
        col = pal_solid[groups[i]]
        h_i = ymaxs[i] - ymins[i]
        w_i = max(float(vals[i]), 0.0)
        if w_i > 0:
            ax.add_patch(FancyBboxPatch(
                (0.0, ymins[i]), w_i, h_i,
                boxstyle=f'round,pad=0,rounding_size={min(rx, 0.22 * h_i):.4f}',
                mutation_aspect=y_lim_top / max(xaxis_max, 1e-6) * (6.8 / fig_h),
                fc=col, ec='none', zorder=2,
            ))
        ax.text(
            xaxis_max * 0.015, ymids[i], wrapped[i],
            ha='left', va='center', fontsize=8.3, color='#111111',
            linespacing=0.95, zorder=3,
        )

    # 2. Left solid vertical pillar per group (identical solid color to bars)
    seen_groups = []
    for g in groups:
        if g not in seen_groups:
            seen_groups.append(g)
    for g in seen_groups:
        g_idx = [i for i, gg in enumerate(groups) if gg == g]
        gy0, gy1 = min(ymins[i] for i in g_idx), max(ymaxs[i] for i in g_idx)
        ax.add_patch(FancyBboxPatch(
            (x_pill_min, gy0), x_pill_max - x_pill_min, gy1 - gy0,
            boxstyle=f'round,pad=0,rounding_size={0.18 * (x_pill_max - x_pill_min):.4f}',
            mutation_aspect=y_lim_top / max(xaxis_max, 1e-6) * (6.8 / fig_h),
            fc=pal_solid[g], ec='none', zorder=2,
        ))
        if show_group_labels:
            ax.text(
                0.5 * (x_pill_min + x_pill_max), 0.5 * (gy0 + gy1), g,
                rotation=90, ha='center', va='center', fontsize=8.5,
                weight='bold', color='#111111', zorder=3,
            )

    # 3. Clean bottom axis segment from 0 to xaxis_max
    ax.plot([0.0, xaxis_max], [0.30, 0.30], color='#111111', lw=1.0, zorder=4)

    # 4. Dashed cutoff line at -log10(0.05) LAST (in front of bars & text), overshooting top & bottom cleanly
    xc = -np.log10(0.05)
    ax.plot([xc, xc], [0.30 - 0.55, y_lim_top - 0.05], ls='--', color='#444444', lw=0.95, clip_on=False, zorder=8)
    ax.text(xc + 0.016 * xaxis_max, y_top_max + 0.14 + cut_strip * 0.42, cutoff_label,
            ha='left', va='center', fontsize=8.0, color='#555555', zorder=9)

    step = 1 if xaxis_max <= 3.5 else (2 if xaxis_max <= 8 else (3 if xaxis_max <= 15 else (5 if xaxis_max <= 25 else 10)))
    brks = np.arange(0, int(np.floor(xaxis_max / step) * step) + 1, step)
    if len(brks) < 2:
        brks = np.array([0.0, round(xaxis_max * 0.8, 1)])

    ax.set_xlim(x_lim_min, xaxis_max * 1.02)
    ax.set_ylim(0.28, y_lim_top)
    ax.set_xticks(brks)
    ax.set_yticks([])
    for sp_ in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis='x', length=3.5, width=0.85, colors='#111111', labelsize=8.4, pad=2.5)
    ax.set_xlabel(xlabel, fontsize=9.2, color='#111111', labelpad=4)
    ax.set_title(title, fontsize=10.2, weight='bold', color='#111111', pad=10)
    return _finish(fig, out_path)


def plot_two_path_enrichment(
    df_path1: pd.DataFrame,
    df_path2: pd.DataFrame,
    top_n: int = 5,
    colors: tuple[str, str] = ('#E86A6C', '#46BDC6'),
    title: str = 'Path 1 vs. Path 2 Functional Enrichment',
    out_path: str | Path | None = None,
):
    """Standalone Figure 2K / 2L panel: manuscript-style compact enrichment bars with Path 1 / Path 2 pillars and in-bar labels."""
    d1 = df_path1.copy()
    d2 = df_path2.copy()
    q1 = 'fdr' if 'fdr' in d1.columns else 'p_value'
    q2 = 'fdr' if 'fdr' in d2.columns else 'p_value'
    d1 = d1[pd.to_numeric(d1[q1], errors='coerce') < 0.05].sort_values(q1).head(top_n).assign(_path='Path 1', _q=lambda d: d[q1].astype(float))
    d2 = d2[pd.to_numeric(d2[q2], errors='coerce') < 0.05].sort_values(q2).head(top_n).assign(_path='Path 2', _q=lambda d: d[q2].astype(float))
    comb = pd.concat([d1, d2], ignore_index=True)
    vals = -np.log10(np.maximum(comb['_q'].to_numpy(float), 1e-300))
    return _draw_compact_pathway_panel(
        terms=comb['term'].astype(str).tolist(),
        vals=vals,
        groups=comb['_path'].tolist(),
        pal_solid={'Path 1': colors[0], 'Path 2': colors[1]},
        show_group_labels=True,
        cutoff_label='FDR = 0.05',
        xlabel=r'$-\log_{10}(\mathrm{FDR})$',
        title=title,
        wrap_chars=54,
        out_path=out_path,
    )


# ==============================================================================
# Figure 3: Single-panel Boxplots (3A CH, 3B DB, 3C Co-exp Z) & 3D Sim Curves
# ==============================================================================
def plot_benchmark_metric(
    scores_df: pd.DataFrame,
    metric: str,
    ylabel: str | None = None,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 3A / 3B / 3C panel matching the manuscript's 7-method earth-to-green boxplot style,
    significance bracket (Welch one-sided t-test vs. best comparator), and unified method legend."""
    default_ylabs = {
        'CH_z': 'Calinski–Harabasz (CH) index',
        'DB_z': 'Davies–Bouldin (DB) index\n(lower better)',
        'coexpression_z': 'Co-expression Z',
    }
    ink, ink2, frame, grid = '#0b0b0b', '#52514e', '#52514e', '#e1e0d9'
    sub = scores_df[scores_df['metric'] == metric]
    present = [m for m in METHOD_ORDER if m in set(sub['method'].astype(str))]
    vals = [
        pd.to_numeric(sub[sub['method'] == m].sort_values('seed')['value'], errors='coerce').dropna().to_numpy(float)
        for m in present
    ]

    fig, ax = plt.subplots(figsize=(6.4, 3.65), constrained_layout=True)
    bp = ax.boxplot(
        vals, positions=range(len(present)), widths=0.62, whis=1.5, patch_artist=True, showmeans=True,
        medianprops=dict(lw=1.35), whiskerprops=dict(lw=0.95), capprops=dict(lw=0.95),
        meanprops=dict(marker='o', markersize=3.2),
        flierprops=dict(marker='o', markersize=2.8, markerfacecolor='none', markeredgewidth=0.75),
    )
    for k, box, wl, wh, cl, ch, fl, md, mn in zip(
        present, bp['boxes'], bp['whiskers'][0::2], bp['whiskers'][1::2],
        bp['caps'][0::2], bp['caps'][1::2], bp['fliers'], bp['medians'], bp['means'],
    ):
        edge = METHOD_COLORS.get(k, '#613a00')
        box.set(facecolor=_tint(edge, 0.35), edgecolor=edge, linewidth=1.1)
        for art in (wl, wh, cl, ch, md):
            art.set_color(edge)
        fl.set_markeredgecolor(edge)
        mn.set_markerfacecolor(edge)
        mn.set_markeredgecolor(edge)

    lo = min(float(v.min()) for v in vals if len(v))
    hi = max(float(v.max()) for v in vals if len(v))
    span = hi - lo if hi > lo else 1.0
    top = hi
    if len(present) >= 2 and present[0] == 'GeneRhythm':
        means = np.array([float(v.mean()) for v in vals])
        is_low = metric == 'DB_z'
        alt = 'less' if is_low else 'greater'
        best = 1 + int(np.nanargmin(means[1:]) if is_low else np.nanargmax(means[1:]))
        p = float(stats.ttest_ind(vals[0], vals[best], equal_var=False, alternative=alt).pvalue)
        top = max(float(v.max()) for v in vals[:best + 1]) + 0.07 * span
        ax.plot([0, 0, best, best], [top - 0.025 * span, top, top, top - 0.025 * span], color=ink, lw=0.9, clip_on=False)
        st = _stars(p)
        ax.text(best / 2.0, top + 0.008 * span, st, ha='center', va='bottom',
                fontsize=9.2 if st != 'n.s.' else 8.0, color=ink)

    y_top = max(hi, top) + 0.17 * span
    if metric == 'coexpression_z':
        zero_frac = 1.5 / (1.5 + 31.235)
        y_lo = -(zero_frac / (1.0 - zero_frac)) * y_top
    else:
        y_lo = 0.0
    ax.set_ylim(y_lo, y_top)
    ax.set_xlim(-0.6, len(present) - 0.4)
    ax.set_xticks([])
    for sp_ in ax.spines.values():
        sp_.set_visible(True)
        sp_.set_color(frame)
        sp_.set_linewidth(0.85)
    ax.tick_params(axis='y', colors=ink2, labelsize=8.4, width=0.8, length=3.0, pad=2.5)
    ax.yaxis.grid(True, color=grid, lw=0.6)
    ax.set_axisbelow(True)
    ax.locator_params(axis='y', nbins=5)
    lo_, hi_ = ax.get_ylim()
    ax.set_yticks([t for t in ax.get_yticks() if t >= 0 and lo_ <= t <= hi_])
    ax.set_ylabel(ylabel or default_ylabs.get(metric, metric), fontsize=9.2, color=ink)
    ax.set_title(title or default_ylabs.get(metric, metric), fontsize=10.0, weight='bold', color=ink, pad=6)

    handles = [Patch(facecolor=_tint(METHOD_COLORS[m], 0.35), edgecolor=METHOD_COLORS[m], linewidth=1.1, label=m) for m in present]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5),
              frameon=False, fontsize=8.4, handlelength=1.4, handleheight=1.0, labelspacing=0.65)
    return _finish(fig, out_path)


def plot_sim_curves(
    summary_df: pd.DataFrame,
    grids_npz: str | Path | None = None,
    title: str = '20-Dataset Simulated Module Recovery: ROC, PR & MCC Curves (Figure 3D)',
    out_path: str | Path | None = None,
):
    """Figure 3D panel matching the manuscript's exact earth-to-green curve palette, in-panel colored score rankings,
    and paired one-sided t-test P-value headers across all 20 simulated datasets."""
    ink, ink2, frame, grid = '#0b0b0b', '#52514e', '#52514e', '#e1e0d9'
    col_map = {'GeneRhythm': 'GeneRhythm_mean', **{m: f'mean_{m}' for m in METHOD_ORDER[1:]}}
    df = summary_df.set_index('metric')

    if grids_npz is not None and Path(grids_npz).exists():
        gz = np.load(grids_npz, allow_pickle=True)
        fpr, rec, frac = gz['fpr'], gz['recall'], gz['frac']
        keys = gz['keys'].astype(str)
        vals = gz['values'].astype(float)
        nf, nr = len(fpr), len(rec)
        pos_rate = (8 * 250 * 249 / 2) / (2000 * 1999 / 2)

        fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.65), constrained_layout=True)
        specs = [
            (axes[0], 'auroc', 'AUROC', fpr, slice(0, nf), 'False positive rate', 'True positive rate'),
            (axes[1], 'auprc', 'AUPRC', rec, slice(nf, nf + nr), 'Recall', 'Precision'),
            (axes[2], 'aumcc', 'AUMCC', frac, slice(nf + nr, None), 'Fraction of pairs called same-module', 'Matthews correlation'),
        ]
        for ax, met, short, xg, sl, xl, yl in specs:
            if met == 'auroc':
                ax.plot([0, 1], [0, 1], ls='--', color='#9a9a9a', lw=0.85, zorder=1)
            elif met == 'auprc':
                ax.axhline(pos_rate, ls='--', color='#9a9a9a', lw=0.85, zorder=1)
            else:
                ax.axhline(0.0, ls='--', color='#9a9a9a', lw=0.85, zorder=1)

            scores = {}
            for m in METHOD_ORDER[::-1]:
                mask = np.array([k.split('|')[2] == m for k in keys])
                if not mask.any():
                    continue
                curve = vals[mask, sl].mean(axis=0)
                scores[m] = float(df.loc[met, col_map[m]])
                ax.plot(xg, curve, color=METHOD_COLORS[m], lw=2.1 if m == 'GeneRhythm' else 1.25,
                        zorder=5 if m == 'GeneRhythm' else 3)

            order = sorted(scores.keys(), key=lambda m: -scores[m])
            tx, ty, va = (0.97, 0.04, 'bottom') if met == 'auroc' else (0.97, 0.96, 'top')
            for i, m in enumerate(order):
                dy = (i if va == 'top' else len(order) - 1 - i) * 0.064
                ax.text(
                    tx, (ty - dy) if va == 'top' else (ty + dy),
                    f'{m}  {scores[m]:.3f}', transform=ax.transAxes, ha='right', va=va,
                    fontsize=7.6, color=METHOD_TEXT_COLORS.get(m, METHOD_COLORS[m]),
                    fontweight='bold' if m == 'GeneRhythm' else 'normal',
                )

            p_val = float(df.loc[met, 'paired_t_p']) if 'paired_t_p' in df.columns else np.nan
            best_c = str(df.loc[met, 'best_comparator']) if 'best_comparator' in df.columns else 'Oscope'
            if np.isfinite(p_val):
                pt = f'{p_val:.1e}'.replace('e-0', 'e-').split('e')
                ptxt = f'{pt[0]}' + (f'×10$^{{{int(pt[1])}}}$' if len(pt) > 1 else '')
                stitle = f'{short}: $P$ = {ptxt} vs {best_c}'
            else:
                stitle = short
            ax.set_title(stitle, fontsize=9.0, color=ink, pad=4)
            ax.set_xlim(xg[0], xg[-1])
            ax.set_ylim(*((-0.05, 0.5) if met == 'aumcc' else (0.0, 1.0)))
            ax.set_xlabel(xl, fontsize=8.6, color=ink)
            ax.set_ylabel(yl, fontsize=8.8, color=ink)
            for sp_ in ax.spines.values():
                sp_.set_visible(True)
                sp_.set_color(frame)
                sp_.set_linewidth(0.85)
            ax.tick_params(axis='both', colors=ink2, labelsize=8.0, width=0.8, length=3.0)
            ax.yaxis.grid(True, color=grid, lw=0.6)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1 if met == 'aumcc' else 0.2))
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.1f'))

        if title:
            fig.suptitle(title, fontsize=10.6, weight='bold', color=ink)
        return _finish(fig, out_path)

    return plot_benchmark_metric(summary_df, 'auroc', title=title, out_path=out_path)


# ==============================================================================
# Figures 4 & 5: Standalone Heatmaps, Scalograms, Venn Overlap, Spatial, Primed, TSS
# ==============================================================================
def _band_index(n: int) -> np.ndarray:
    pos = np.arange(n) / max(n - 1, 1)
    return np.where(pos < 1.0 / 3.0 - 1e-9, 0, np.where(pos > 2.0 / 3.0 + 1e-9, 2, 1))


def plot_rhythm_vs_expr_heatmap(
    rhythm_mat: np.ndarray,
    expr_mat: np.ndarray,
    features: list[str],
    group_labels: tuple[str, str] = ('Case', 'Control'),
    n_case_expr: int | None = None,
    feature_type: str = 'gene',
    use_max_expr: bool = False,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 4A / 4F / 5B / 5G panel matching the manuscript's vertical viridis heatmaps:
    20 features along the x-axis, Case (top) vs. Control (bottom) with left blue/orange group bars,
    Purple/Green/Red frequency-band strip on the rhythm panel, PowerNorm(0.3) viridis rhythm scale,
    and linear viridis expression/accessibility scale."""
    rm = np.asarray(rhythm_mat, float)
    em = np.asarray(expr_mat, float)
    rm_norm = rm / np.maximum(np.nanmean(rm, axis=0, keepdims=True), 1e-30)
    r_vmax = max(float(np.nanpercentile(rm_norm, 99)), 1e-6)
    r_norm = mcolors.PowerNorm(0.3, vmin=0.0, vmax=r_vmax, clip=True)

    e_vmin = 0.0 if float(np.nanmin(em)) > -1e-9 else float(np.nanmin(em))
    e_vmax = float(np.nanmax(em)) if use_max_expr else float(np.nanpercentile(em, 99))
    if e_vmax <= e_vmin:
        e_vmax = e_vmin + 1.0
    e_norm = mcolors.Normalize(vmin=e_vmin, vmax=e_vmax)

    split_r = rm.shape[0] // 2
    split_e = n_case_expr if n_case_expr is not None else em.shape[0] // 2
    n_f = len(features)
    case_col, ctl_col = '#3A7DC9', '#F28C28'
    band_cmap = mcolors.ListedColormap([BAND_COLORS['high'], BAND_COLORS['mid'], BAND_COLORS['low']])
    grp_cmap = mcolors.ListedColormap([case_col, ctl_col])

    fig = plt.figure(figsize=(10.6, 4.35))
    # Layout: [left group bar | rhythm heatmap | band bar | rhythm cbar]  gap  [left group bar | expr heatmap | expr cbar]
    y0, h = 0.27, 0.56
    specs = [
        dict(which='rhythm', mat=rm_norm, norm=r_norm, split=split_r, x0=0.095, w=0.335,
             stitle='Rhythm power'),
        dict(which='expr', mat=em, norm=e_norm, split=split_e, x0=0.585, w=0.335,
             stitle='Accessibility (n.s.)' if feature_type == 'peak' else 'Expression (n.s.)'),
    ]
    for sp_ in specs:
        mat, split, x0, w = sp_['mat'], sp_['split'], sp_['x0'], sp_['w']
        nr = mat.shape[0]
        ax = fig.add_axes([x0, y0, w, h])
        ax.imshow(mat, aspect='auto', cmap='viridis', norm=sp_['norm'], interpolation='nearest')
        ax.axhline(split - 0.5, color='#111111', lw=1.35)
        ax.set_yticks([])
        ax.set_xticks(np.arange(n_f))
        ax.set_xticklabels([str(f)[:24] for f in features], rotation=90, fontsize=7.6,
                           style='italic' if feature_type == 'gene' else 'normal')
        ax.tick_params(axis='x', length=2.5, width=0.6, pad=2.0)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)
            spine.set_color('#222222')
        ax.set_title(sp_['stitle'], fontsize=9.8, weight='bold', color='#111111', pad=6)

        # Left Case / Control color strip + labels
        gb = fig.add_axes([x0 - 0.015, y0, 0.010, h])
        gb.imshow(np.r_[np.zeros(split), np.ones(nr - split)][:, None], aspect='auto', cmap=grp_cmap, vmin=0, vmax=1)
        gb.axis('off')
        fig.text(x0 - 0.020, y0 + h * (1.0 - (split / 2.0) / nr), group_labels[0],
                 ha='right', va='center', fontsize=8.0, color='#111111')
        fig.text(x0 - 0.020, y0 + h * (1.0 - (split + (nr - split) / 2.0) / nr), group_labels[1],
                 ha='right', va='center', fontsize=8.0, color='#111111')

        if sp_['which'] == 'rhythm':
            bb = fig.add_axes([x0 + w + 0.008, y0, 0.012, h])
            bidx = _band_index(split)
            bidx2 = _band_index(nr - split)
            bb.imshow(np.r_[bidx, bidx2][:, None], aspect='auto', cmap=band_cmap, vmin=0, vmax=2)
            bb.axis('off')
            cb_ax = fig.add_axes([x0 + w + 0.028, y0 + 0.05, 0.014, h * 0.72])
            tk = [0.0]
            for tv in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
                if tv <= r_vmax and float(r_norm(tv)) - float(r_norm(tk[-1])) >= 0.12:
                    tk.append(tv)
            cb = fig.colorbar(mcm.ScalarMappable(r_norm, 'viridis'), cax=cb_ax, ticks=tk)
            cb.set_ticklabels([f'{d:g}' for d in tk])
            cb_ax.minorticks_off()
        else:
            cb_ax = fig.add_axes([x0 + w + 0.010, y0 + 0.05, 0.014, h * 0.72])
            cb = fig.colorbar(mcm.ScalarMappable(e_norm, 'viridis'), cax=cb_ax, ticks=mticker.MaxNLocator(5))
        cb_ax.tick_params(labelsize=7.6, length=2.2, width=0.6)
        cb.outline.set_linewidth(0.6)

    if title:
        fig.suptitle(title, fontsize=10.8, weight='bold', y=0.96, color='#111111')
    return _finish(fig, out_path)


def plot_case_control_scalogram(
    scal_case: np.ndarray,
    scal_ctl: np.ndarray,
    periods: np.ndarray,
    group_labels: tuple[str, str] = ('Disease', 'Control'),
    x_extent: tuple[float, float] = (0.0, 1.0),
    x_label: str = 'Normalized trajectory',
    y_label: str = '1 / Frequency (period)',
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 4B / 4G / 5D / 5J panel: Case vs. Control scalograms on unified log10 scale with Purple/Green/Red band bar."""
    s1 = np.asarray(scal_case, float)
    s2 = np.asarray(scal_ctl, float)
    per = np.asarray(periods, float)
    g_dense = np.linspace(x_extent[0], x_extent[1], s1.shape[1])
    top = max(float(s1.max()), float(s2.max()), 1e-12)
    x_span = float(g_dense[-1] - g_dense[0])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.35), constrained_layout=True)
    im = None
    for idx_a, (ax, sc, glbl) in enumerate(zip(axes, (s1, s2), group_labels)):
        lg = np.clip(np.log10(np.maximum(sc, top * 1e-4) / top), -4.0, 0.0)
        im = ax.contourf(g_dense, per, lg, levels=np.linspace(-4.0, 0.0, 17), cmap='seismic')
        ax.invert_yaxis()
        ax.set_xlabel(x_label, fontsize=8.8)
        ax.set_ylabel(y_label, fontsize=8.8)
        ax.set_title(glbl, fontsize=9.8, weight='bold')
        ax.tick_params(labelsize=8.0)
        if idx_a == 1:
            _add_band_strip(ax, float(per.min()), float(per.max()), float(g_dense[-1]) + 0.015 * x_span, 0.03 * x_span)

    cb = fig.colorbar(im, ax=axes.ravel().tolist(), ticks=[-4, -3, -2, -1, 0], fraction=0.028, pad=0.045)
    cb.set_ticklabels(['1e-4', '1e-3', '0.01', '0.1', '1'])
    cb.set_label('Relative wavelet power', fontsize=8.2)
    cb.ax.tick_params(labelsize=7.5)
    if title:
        fig.suptitle(title, fontsize=10.8, weight='bold')
    return _finish(fig, out_path)


def _solve_venn_geometry(n_left: int, n_both: int, n_right: int, rmax: float = 1.0):
    """Exact area-proportional 2-circle Venn geometry (centers c1, c2 and radii r1, r2)."""
    n1 = max(n_left + n_both, 1)
    n2 = max(n_right + n_both, 1)
    kk = rmax / np.sqrt(max(n1, n2))
    r1 = kk * np.sqrt(n1)
    r2 = kk * np.sqrt(n2)
    target = np.pi * (kk ** 2) * n_both
    if n_both <= 0:
        d = r1 + r2 + 0.12 * rmax
    elif n_both >= min(n1, n2):
        d = abs(r1 - r2) * 0.5
    else:
        def _lens(dist: float) -> float:
            if dist >= r1 + r2:
                return 0.0
            if dist <= abs(r1 - r2):
                return float(np.pi * min(r1, r2) ** 2)
            a1 = np.clip((dist ** 2 + r1 ** 2 - r2 ** 2) / (2.0 * dist * r1), -1.0, 1.0)
            a2 = np.clip((dist ** 2 + r2 ** 2 - r1 ** 2) / (2.0 * dist * r2), -1.0, 1.0)
            sq = max((-dist + r1 + r2) * (dist + r1 - r2) * (dist - r1 + r2) * (dist + r1 + r2), 0.0)
            return float(r1 ** 2 * np.arccos(a1) + r2 ** 2 * np.arccos(a2) - 0.5 * np.sqrt(sq))
        d = float(optimize.brentq(lambda x: _lens(x) - target, abs(r1 - r2) + 1e-9, r1 + r2 - 1e-9, xtol=1e-10))
    total_w = r1 + d + r2
    c1 = -0.5 * total_w + r1
    c2 = c1 + d
    return c1, c2, r1, r2


def plot_overlap_venn(
    per_feature_df: pd.DataFrame,
    deg_df: pd.DataFrame,
    endpoint: str,
    feature_type: str = 'gene',
    colors: tuple[str, str] | None = None,
    n_primed: int | None = None,
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 4C / 4H / 5C / 5I panel: exact area-proportional borderless Venn diagram
    matching the manuscript (with optional inner yellow Primed circle for Figure 5I)."""
    r_lbl, s_lbl = ('DRP', 'DAP') if feature_type == 'peak' else ('DRG', 'DEG')
    bh_col = f'{endpoint}__bh'
    drg_set = set(per_feature_df.loc[per_feature_df[bh_col] < 0.05, 'gene'].astype(str))
    de_set = set(deg_df.loc[deg_df['pvals_adj'] < 0.05, 'names'].astype(str))
    n_left = len(drg_set - de_set)
    n_both = len(drg_set & de_set)
    n_right = len(de_set - drg_set)

    if colors is None:
        colors = ('#8CC7C4', '#E6B3F0') if feature_type == 'peak' else ('#6A9FC9', '#F28E96')
    c1, c2, r1, r2 = _solve_venn_geometry(n_left, n_both, n_right, rmax=1.0)

    fig, ax = plt.subplots(figsize=(4.6, 3.65), constrained_layout=True)
    ax.add_patch(Circle((c1, 0.0), r1, fc=colors[0], alpha=0.80, ec='none', zorder=2))
    ax.add_patch(Circle((c2, 0.0), r2, fc=colors[1], alpha=0.68, ec='none', zorder=3))

    xl_lo, xl_hi = c1 - r1, min(c1 + r1, c2 - r2)
    xb_lo, xb_hi = max(c1 - r1, c2 - r2), min(c1 + r1, c2 + r2)
    xr_lo, xr_hi = max(c2 - r2, c1 + r1), c2 + r2

    ax.text(0.5 * (xl_lo + xl_hi), 0.0, f'{n_left}', ha='center', va='center', fontsize=10.6, color='#111111', zorder=6)
    if n_both > 0:
        ax.text(0.5 * (xb_lo + xb_hi), 0.0, f'{n_both}', ha='center', va='center', fontsize=10.6, color='#111111', zorder=6)
    ax.text(0.5 * (xr_lo + xr_hi), 0.0, f'{n_right}', ha='center', va='center', fontsize=10.6, color='#111111', zorder=6)

    if n_primed is not None and n_primed > 0:
        rp = r1 * np.sqrt(n_primed / max(n_left + n_both, 1))
        px = 0.5 * (xl_lo + xl_hi)
        py = -0.52 * r1
        ax.add_patch(Circle((px, py), rp, fc='#E9E58A', alpha=0.95, ec='none', zorder=5))
        ax.annotate(f'Primed {n_primed}', xy=(px, py), xytext=(px - 0.12, -r1 - 0.18),
                    ha='center', va='top', fontsize=8.6, color='#111111',
                    arrowprops=dict(arrowstyle='-', color='#555555', lw=0.8), zorder=7)

    top_y = max(r1, r2) + 0.14
    ax.text(min(c1, -0.45), top_y, f'Significant {r_lbl}', ha='center', va='bottom', fontsize=9.8, color='#111111')
    ax.text(max(c2, 0.45), top_y, f'Significant {s_lbl}', ha='center', va='bottom', fontsize=9.8, color='#111111')

    xlo = min(c1 - r1, c2 - r2) - 0.22
    xhi = max(c1 + r1, c2 + r2) + 0.22
    ylo = -max(r1, r2) - (0.42 if n_primed else 0.18)
    yhi = top_y + 0.24
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title(title or f'{r_lbl} vs. {s_lbl} Overlap', fontsize=10.2, weight='bold', color='#111111', pad=6)
    return _finish(fig, out_path)


def plot_spatial_trajectories(
    xy: np.ndarray,
    layers: np.ndarray,
    cross_start: np.ndarray,
    cross_end: np.ndarray,
    intra_start: np.ndarray,
    intra_end: np.ndarray,
    hires_image: str | Path | np.ndarray | None = None,
    hires_scale: float = 1.0,
    title: str = 'LIBD Human DLPFC (Section 151673) Spatial Trajectories (Figure 5A)',
    out_path: str | Path | None = None,
):
    """Standalone Figure 5A panel matching the manuscript: H&E histology tissue background (when provided),
    cortical-layer Visium spots, clean black Cross Layers and Intra Layer (WM) arrows, and right-side legend."""
    xy = np.asarray(xy, float)
    layers = np.asarray(layers, str)
    order = ['Layer1', 'Layer2', 'Layer3', 'Layer4', 'Layer5', 'Layer6', 'WM']
    pal = {'Layer1': '#1f77b4', 'Layer2': '#ff7f0e', 'Layer3': '#2ca02c', 'Layer4': '#d62728',
           'Layer5': '#9467bd', 'Layer6': '#8c564b', 'WM': '#e377c2'}
    ok = np.isin(layers, order)

    sc_ = float(hires_scale) if hires_image is not None else 1.0
    x = xy[:, 1] * sc_
    y = xy[:, 0] * sc_
    cs = np.array([cross_start[1] * sc_, cross_start[0] * sc_], float)
    ce = np.array([cross_end[1] * sc_, cross_end[0] * sc_], float)
    is_ = np.array([intra_start[1] * sc_, intra_start[0] * sc_], float)
    ie = np.array([intra_end[1] * sc_, intra_end[0] * sc_], float)

    fig, ax = plt.subplots(figsize=(6.4, 5.15), constrained_layout=True)
    if hires_image is not None:
        if isinstance(hires_image, (str, Path)):
            from PIL import Image
            im = np.asarray(Image.open(hires_image).convert('RGB'))
        else:
            im = np.asarray(hires_image)
        ax.imshow(im, interpolation='lanczos', zorder=1)
        pad = 45.0
    else:
        pad = 0.05 * max(float(np.ptp(x[ok])), float(np.ptp(y[ok])), 1.0)

    lo = np.array([x[ok].min(), y[ok].min()]) - pad
    hi = np.array([x[ok].max(), y[ok].max()]) + pad
    ax.scatter(x[ok], y[ok], s=11.0, c=[pal[l] for l in layers[ok]], lw=0, alpha=0.88, rasterized=True, zorder=2)

    for s_, e_, lbl, frac, off, ha in [
        (cs, ce, 'Cross Layers', 0.55, (10, 0), 'left'),
        (is_, ie, 'Intra Layer (WM)', 0.50, (0, -14), 'center'),
    ]:
        arr = FancyArrowPatch(
            tuple(s_), tuple(e_),
            arrowstyle='-|>,head_length=0.55,head_width=0.3',
            mutation_scale=13, color='#111111', lw=2.0, shrinkA=0, shrinkB=0, zorder=4,
        )
        ax.add_patch(arr)
        mid = s_ + frac * (e_ - s_)
        ax.annotate(lbl, xy=tuple(mid), xytext=off, textcoords='offset points',
                    fontsize=9.4, ha=ha, va='center', color='#111111', zorder=5)

    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(hi[1], lo[1])
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values():
        sp_.set_linewidth(0.85)
        sp_.set_color('#222222')
    ax.set_xlabel('Spatial 1', fontsize=9.6, color='#111111', labelpad=6)
    ax.set_ylabel('Spatial 2', fontsize=9.6, color='#111111', labelpad=6)
    if title:
        ax.set_title(title, fontsize=10.2, weight='bold', color='#111111', pad=8)

    handles = [
        Line2D([], [], marker='o', ls='', ms=5.5, mfc=pal[l], mec='none',
               label=(l.replace('Layer', 'Layer ') if l != 'WM' else 'WM'))
        for l in order
    ]
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5),
              frameon=False, fontsize=8.8, handletextpad=0.35, labelspacing=0.6)
    return _finish(fig, out_path)


def plot_enrichment_bars(
    enrich_df: pd.DataFrame,
    top_n: int = 10,
    color: str = PATHWAY_BLUE,
    title: str = 'Pathways & GOs',
    out_path: str | Path | None = None,
):
    """Standalone manuscript-style enrichment bar chart (Figures 4D, 4I, 5F, 5L, 6H–6K):
    solid rounded bars, left color pillar, in-bar wrapped text, and overshooting dashed FDR = 0.05 cutoff."""
    df = enrich_df.copy()
    q_col = 'fdr' if 'fdr' in df.columns else ('q_BH_family' if 'q_BH_family' in df.columns else 'p_value')
    df = df[pd.to_numeric(df[q_col], errors='coerce') < 0.05].sort_values(q_col).head(top_n)
    vals = -np.log10(np.maximum(df[q_col].to_numpy(float), 1e-300))
    return _draw_compact_pathway_panel(
        terms=df['term'].astype(str).tolist(),
        vals=vals,
        groups=['Enrichment'] * len(df),
        pal_solid={'Enrichment': color},
        show_group_labels=False,
        cutoff_label='FDR = 0.05',
        xlabel=r'$-\log_{10}(\mathrm{FDR})$',
        title=title,
        wrap_chars=54,
        out_path=out_path,
    )


def plot_external_concordance(
    disc_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    endpoint: str = 'high_power',
    highlight_gene: str = 'S100A8',
    title: str = 'External COVID-19 Cohort Directional Concordance (Figure S9)',
    out_path: str | Path | None = None,
):
    """Standalone Figure S9 panel: discovery vs. external cohort permutation z-scores."""
    z_col, bh_col = f'{endpoint}__z', f'{endpoint}__bh'
    d1 = disc_df.set_index('gene')
    d2 = ext_df.set_index('gene')
    drgs = d1.index[d1[bh_col] < 0.05]
    shared = drgs.intersection(d2.index[d2[z_col].notna()])
    x = d1.loc[shared, z_col].to_numpy(float)
    y = d2.loc[shared, z_col].to_numpy(float)
    conc = 100.0 * float((x * y > 0).mean())

    fig, ax = plt.subplots(figsize=(5.4, 4.2), constrained_layout=True)
    ax.axhline(0, ls=':', color=GRAY, lw=0.8)
    ax.axvline(0, ls=':', color=GRAY, lw=0.8)
    agree = x * y > 0
    ax.scatter(x[~agree], y[~agree], s=18, color=GRAY, alpha=0.65, lw=0, label=f'Discordant ({int((~agree).sum())})')
    ax.scatter(x[agree], y[agree], s=22, color=BLUE, alpha=0.82, lw=0.3, edgecolor='#222222', label=f'Concordant ({int(agree.sum())}, {conc:.1f}%)')
    if highlight_gene in shared:
        gx, gy = float(d1.loc[highlight_gene, z_col]), float(d2.loc[highlight_gene, z_col])
        ax.scatter([gx], [gy], s=60, color=RED, zorder=6, edgecolor='white', lw=0.8)
        ax.annotate(highlight_gene, xy=(gx, gy), xytext=(7, 5), textcoords='offset points', fontsize=8.8, weight='bold', style='italic', color=RED)
    ax.set_xlabel(f'Discovery cohort z-score ({endpoint})', fontsize=9)
    ax.set_ylabel(f'External cohort z-score ({endpoint})', fontsize=9)
    ax.set_title(title, fontsize=10, weight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    _style_ax(ax)
    return _finish(fig, out_path)


def plot_primed_genes(
    atac_drp_df: pd.DataFrame,
    atac_dap_df: pd.DataFrame,
    rna_drg_df: pd.DataFrame,
    rna_deg_df: pd.DataFrame,
    primed_df: pd.DataFrame,
    title: str = 'Strictly Chromatin-Primed Genes Across Four Multi-Omic Tests (Figure 5H & Figure S10)',
    out_path: str | Path | None = None,
):
    """Standalone Figure 5H / S10 panel: 4-test -log10(BH FDR) comparison across all 23 strictly chromatin-primed genes."""
    am = atac_drp_df.set_index('gene')
    ad = atac_dap_df.set_index('names')
    rm = rna_drg_df.set_index('gene')
    rd = rna_deg_df.set_index('names')
    rows = []
    for _, r in primed_df.iterrows():
        g, pk = str(r['gene']), str(r['peak'])
        rows.append(dict(
            gene=g,
            aDRP=-np.log10(max(float(am.loc[pk, 'full_power__bh']), 1e-300)),
            aDAP=-np.log10(max(float(ad.loc[pk, 'pvals_adj']), 1e-300)),
            rDRG=-np.log10(max(float(rm.loc[g, 'full_power__bh']), 1e-300)),
            rDEG=-np.log10(max(float(rd.loc[g, 'pvals_adj']), 1e-300)),
        ))
    pdf = pd.DataFrame(rows).sort_values('aDRP', ascending=True).reset_index(drop=True)
    y = np.arange(len(pdf))
    fig, ax = plt.subplots(figsize=(6.4, max(4.2, 0.22 * len(pdf) + 1.0)), constrained_layout=True)
    ax.axvline(-np.log10(0.05), ls='--', color=RED, lw=1.0, zorder=1)
    ax.hlines(y, 0, pdf['aDRP'], color=BLUE, lw=1.3, alpha=0.55, zorder=2)
    ax.scatter(pdf['aDRP'], y, s=34, color=BLUE, marker='o', zorder=5, label='scATAC DRP (FDR < 0.05)')
    ax.scatter(pdf['aDAP'], y, s=24, color=ORANGE, marker='s', zorder=4, label='scATAC DAP (n.s.)')
    ax.scatter(pdf['rDRG'], y, s=24, color=GREEN, marker='^', zorder=4, label='scRNA DRG (n.s.)')
    ax.scatter(pdf['rDEG'], y, s=24, color=GRAY, marker='D', zorder=3, label='scRNA DEG (n.s.)')
    ax.set_yticks(y)
    ax.set_yticklabels(pdf['gene'], fontsize=8.0, style='italic')
    ax.set_xlabel(r'$-\log_{10}(\mathrm{BH\ FDR})$ across four multi-omic tests', fontsize=9)
    ax.set_title(title, fontsize=9.8, weight='bold')
    ax.text(-np.log10(0.05) + 0.35, 0.4, 'FDR = 0.05', fontsize=8, color=RED, weight='bold')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    _style_ax(ax)
    return _finish(fig, out_path)


# ==============================================================================
# Figure 6: Standalone Ranking, Overlap, Drug, Pathway, KM Curve & Forest Plot
# ==============================================================================
def plot_perturbation_ranking(
    gene_df: pd.DataFrame,
    top_n: int = 15,
    title: str = 'Top Rhythmic In Silico Perturbation Markers',
    out_path: str | Path | None = None,
):
    """Standalone Figure 6B / 6D panel: top significant single-gene perturbation targets."""
    df = gene_df.copy()
    name_col = 'target' if 'target' in df.columns else 'gene'
    sig = df[df['adjusted_P_maxT'] < 0.05].sort_values(['adjusted_P_maxT', 'z'], ascending=[True, False]).head(top_n)
    sig = sig.iloc[::-1]
    vals = -np.log10(np.maximum(sig['adjusted_P_maxT'].to_numpy(float), 1e-300))
    is_de = sig['DE_significant'].astype(bool).to_numpy() if 'DE_significant' in sig.columns else np.ones(len(sig), bool)

    fig, ax = plt.subplots(figsize=(6.4, max(3.6, 0.28 * len(sig) + 1.0)), constrained_layout=True)
    y = np.arange(len(sig))
    cols = [BLUE if d else RED for d in is_de]
    ax.barh(y, vals, color=cols, edgecolor='#222222', lw=0.45, height=0.72)
    ax.set_yticks(y)
    ax.set_yticklabels(sig[name_col].astype(str), fontsize=8.2, style='italic')
    ax.axvline(-np.log10(0.05), ls='--', color='#555555', lw=0.9)
    ax.legend(handles=[Patch(fc=RED, ec='#222222', label='Missed by static DE'), Patch(fc=BLUE, ec='#222222', label='Also static DE')],
              frameon=False, fontsize=8, loc='lower right')
    ax.set_xlabel(r'$-\log_{10}(\mathrm{maxT\ FWER})$', fontsize=9)
    ax.set_title(title, fontsize=10, weight='bold')
    _style_ax(ax)
    return _finish(fig, out_path)


def plot_perturbation_overlap(
    overlap_df: pd.DataFrame,
    n_overlap: int,
    n_reference: int,
    hyper_p: float,
    top_n: int = 20,
    ref_label: str = 'GENCODE COVID-19\nannotation database',
    n_pert_sig: int | None = None,
    fill_color: str = '#A7C9E9',
    title: str | None = None,
    out_path: str | Path | None = None,
):
    """Standalone Figure 6C / 6E panel matching the manuscript's area-proportional Venn diagram
    plus lime-framed 3-column overlap gene box (non-DE perturbation-only genes highlighted in red)."""
    df = overlap_df.copy()
    name_col = 'gene' if 'gene' in df.columns else 'target'
    if 'DE_significant' not in df.columns:
        df['DE_significant'] = False
    df['_de'] = df['DE_significant'].astype(bool)
    z_col = 'z' if 'z' in df.columns else ('minus_log10_FDR' if 'minus_log10_FDR' in df.columns else None)
    n_all = len(df)
    truncated = n_all > top_n
    if truncated:
        if z_col is not None:
            df = df.sort_values(['_de', z_col, name_col], ascending=[True, False, True]).head(top_n)
        else:
            df = df.sort_values(['_de', name_col], ascending=[True, True]).head(top_n)
    df = df.sort_values(['_de', name_col], ascending=[True, True]).reset_index(drop=True)

    disp = df[name_col].astype(str).tolist()
    cols = ['#111111' if d else '#BC1F1D' for d in df['_de']]
    if truncated:
        disp.append('...')
        cols.append('#555555')

    n_left = max(int(n_reference) - int(n_overlap), 0)
    n_both = int(n_overlap)
    n_right = max((int(n_pert_sig) if n_pert_sig is not None else max(n_both, n_all)) - n_both, 0)
    c1, c2, r1, r2 = _solve_venn_geometry(n_left, n_both, n_right, rmax=0.92)
    rmax = max(r1, r2)

    fig, ax = plt.subplots(figsize=(5.4, 4.9), constrained_layout=True)
    cy = 1.15
    ax.add_patch(Circle((c1, cy), r1, fc='#D9D9D9', alpha=0.85, ec='none', zorder=2))
    ax.add_patch(Circle((c2, cy), r2, fc=fill_color, alpha=0.52, ec='none', zorder=3))

    xl_lo, xl_hi = c1 - r1, min(c1 + r1, c2 - r2)
    xb_lo, xb_hi = max(c1 - r1, c2 - r2), min(c1 + r1, c2 + r2)
    xr_lo, xr_hi = max(c2 - r2, c1 + r1), c2 + r2

    ax.text(0.5 * (xl_lo + xl_hi), cy, f'{n_left}', ha='center', va='center', fontsize=10.2, color='#111111', zorder=6)
    ax.text(0.5 * (xb_lo + xb_hi), cy, f'{n_both}', ha='center', va='center', fontsize=10.2, color='#111111', zorder=6)
    ax.text(0.5 * (xr_lo + xr_hi), cy, f'{n_right}', ha='center', va='center', fontsize=10.2, color='#111111', zorder=6)

    top_y = cy + rmax + 0.14
    ax.text(-0.84, top_y, ref_label, ha='center', va='bottom', fontsize=8.8, color='#111111', linespacing=1.15)
    ax.text(0.84, top_y, 'Significant frequency\nperturbation genes', ha='center', va='bottom', fontsize=8.8, color='#111111', linespacing=1.15)

    # Lime-green connector + 3-column overlap gene box below
    ncol = 3
    nr = int(np.ceil(len(disp) / ncol))
    box_w = 3.10
    box_x0 = -0.5 * box_w
    pitch = 0.21
    pad_y = 0.16
    box_top = cy - rmax - 0.22
    box_h = 2 * pad_y + max(nr - 1, 0) * pitch
    box_bot = box_top - box_h
    xb_mid = 0.5 * (xb_lo + xb_hi)
    ax.plot([xb_mid, xb_mid], [cy - 0.18, box_top], color='#C3DF00', lw=1.25, zorder=4)
    ax.add_patch(Rectangle((box_x0, box_bot), box_w, box_h, fc='white', ec='#C3DF00', lw=1.35, zorder=5))
    for j, (g_txt, g_col) in enumerate(zip(disp, cols)):
        dcol = j // nr
        drow = j % nr
        gx = box_x0 + 0.14 + dcol * (box_w / ncol)
        gy = box_top - pad_y - drow * pitch
        ax.text(gx, gy, g_txt, ha='left', va='center', fontsize=8.0, color=g_col, zorder=6)

    ax.set_xlim(-1.72, 1.72)
    ax.set_ylim(box_bot - 0.12, top_y + 0.56)
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=9.6, weight='bold', color='#111111', pad=4)
    return _finish(fig, out_path)


PDAC_FDA_DRUGS = {
    'CAPECITABINE', 'PACLITAXEL', 'FLUOROURACIL', 'GEMCITABINE',
    'ERLOTINIB', 'IRINOTECAN', 'OXALIPLATIN', 'NAB-PACLITAXEL',
}
PDAC_TRIAL_DRUGS = {
    'TETRAHYDROURIDINE', 'RALTITREXED', 'TEGAFUR', 'TRIFLURIDINE',
    'MARIMASTAT', 'CETUXIMAB', 'OLAPARIB', 'TRAMETINIB',
}


def _prepare_drug_rows(
    drug_df: pd.DataFrame,
    top_n: int = 15,
    fda_drugs: set[str] | None = None,
    trial_drugs: set[str] | None = None,
) -> pd.DataFrame:
    """Normalize raw `PL.run_perturbation` drug table into Figure 6G rows by collapsing identical-target
    tied drugs into one row and tagging FDA-approved (#6E0887) and clinical-trial (#0A8783) drugs."""
    if 'shown_labels' in drug_df.columns and 'shown_colors' in drug_df.columns:
        return drug_df.head(top_n).copy().reset_index(drop=True)

    fda = {s.upper() for s in (PDAC_FDA_DRUGS if fda_drugs is None else fda_drugs)}
    trl = {s.upper() for s in (PDAC_TRIAL_DRUGS if trial_drugs is None else trial_drugs)}

    df = drug_df.copy()
    if 'tested' in df.columns:
        df = df[df['tested'].astype(str).str.lower().isin(('true', '1'))]
    if 'adjusted_P_maxT' in df.columns:
        sig = df[df['adjusted_P_maxT'] < 0.05]
        if len(sig):
            df = sig
        sort_cols = ['adjusted_P_maxT'] + (['z'] if 'z' in df.columns else [])
        asc = [True] + ([False] if 'z' in df.columns else [])
        df = df.sort_values(sort_cols, ascending=asc)
    name_col = 'label' if 'label' in df.columns else ('drug' if 'drug' in df.columns else 'target')
    vals = df['minus_log10_FDR'].to_numpy(float) if 'minus_log10_FDR' in df.columns else -np.log10(np.maximum(df['adjusted_P_maxT'].to_numpy(float), 1e-300))
    df = df.assign(ml10_val=vals)

    # Collapse drugs sharing identical target sets (or identical z & FWER to 1e-9)
    groups = []
    seen = {}
    for row in df.itertuples():
        nm = _cap_first(str(getattr(row, name_col)).strip())
        ml10 = float(row.ml10_val)
        key = str(getattr(row, 'target_sets')) if hasattr(row, 'target_sets') else (
            str(getattr(row, 'targets')) if hasattr(row, 'targets') else (
                round(ml10, 9), round(float(getattr(row, 'z', 0.0)), 9)
            )
        )
        if key not in seen:
            seen[key] = len(groups)
            groups.append([ml10, []])
        groups[seen[key]][1].append(nm)

    rows_out = []
    for ml10, names in groups[:top_n]:
        f_list = sorted([x for x in names if x.upper() in fda])
        t_list = sorted([x for x in names if x.upper() in trl and x.upper() not in fda])
        o_list = sorted([x for x in names if x.upper() not in fda and x.upper() not in trl])
        if f_list or t_list:
            shown = f_list + t_list
        else:
            shown = o_list[:1]
        cols = ['#6E0887' if x.upper() in fda else ('#0A8783' if x.upper() in trl else 'black') for x in shown]
        rows_out.append(dict(
            minus_log10_FDR=ml10,
            shown_labels='|'.join(shown),
            shown_colors='|'.join(cols),
        ))
    return pd.DataFrame(rows_out)


def _fig6g_axis_spec(values: np.ndarray, floor_max: float = 1.5):
    m = max(float(np.max(values)) if len(values) else floor_max, floor_max)
    steps = [0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500]
    step = next(s for s in steps if m / s <= 5.5)
    last = np.ceil(m / step - 1e-9) * step
    return float(last + 0.3 * step), np.arange(0, last + 1e-9, step)


def plot_drug_perturbation(
    drug_df: pd.DataFrame,
    top_n: int = 15,
    fda_drugs: set[str] | None = None,
    trial_drugs: set[str] | None = None,
    title: str = 'PDAC drug perturbation (Figure 6G, Left)',
    out_path: str | Path | None = None,
):
    """Standalone Figure 6G (left) panel matching the manuscript's exact warm-beige bars, overlaid drug labels
    (FDA-approved drugs in purple #6E0887 with red frame; clinical trial drugs in teal #0A8783), and FWER = 0.05 cutoff."""
    ddf = _prepare_drug_rows(drug_df, top_n=top_n, fda_drugs=fda_drugs, trial_drugs=trial_drugs)
    n = len(ddf)
    d_vals = ddf['minus_log10_FDR'].to_numpy(float)
    lbl_col = 'shown_labels'
    col_src = ddf['shown_colors'].astype(str).tolist()
    xmax, ticks = _fig6g_axis_spec(d_vals)

    fig, ax = plt.subplots(figsize=(6.4, max(4.2, 0.28 * n + 1.0)), constrained_layout=True)
    y = np.arange(n)
    ax.barh(y, d_vals, color=BEIGE, edgecolor='none', height=0.76, zorder=2)

    # Fix final axis limits and styling BEFORE measuring inline text widths so spacing is exact
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(n - 0.25, -1.25)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    for sp_ in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis='x', length=3.5, width=0.85, colors='#111111', labelsize=8.4, pad=2.5)
    ax.set_ylabel('Drug', fontsize=9.2, color='#111111', labelpad=6)
    ax.set_xlabel(r'$-\log_{10}(\mathrm{FWER})$', fontsize=9.2, color='#111111', labelpad=4)
    ax.set_title(title, fontsize=10.2, weight='bold', color='#111111', pad=10)

    # Render inline multi-color drug labels overlaid directly on the beige bars (identical to Figure 6G)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    x_inset = xmax * 0.015
    gap_x = xmax * 0.014

    for j in range(n):
        labs = [s.strip() for s in str(ddf.loc[j, lbl_col]).split('|') if s.strip()]
        cols = [s.strip() for s in str(col_src[j]).split('|') if s.strip()]
        if len(cols) < len(labs):
            cols = cols + ['#111111'] * (len(labs) - len(cols))
        xx = x_inset
        for k, (lab, col) in enumerate(zip(labs, cols)):
            c_up = col.upper()
            txt_col = '#6E0887' if ('6E0887' in c_up or 'PURPLE' in c_up) else ('#0A8783' if ('0A8783' in c_up or 'TEAL' in c_up) else '#111111')
            bbox_kw = dict(boxstyle='square,pad=0.14', fc='none', ec='#E31A1C', lw=0.9) if txt_col == '#6E0887' else None
            t_obj = ax.text(xx, j, lab, ha='left', va='center', fontsize=8.4, color=txt_col, bbox=bbox_kw, zorder=4)
            bb = t_obj.get_window_extent(renderer=renderer)
            x_end = float(inv.transform((bb.x1, bb.y0))[0])
            xx = x_end + (gap_x * 1.45 if txt_col == '#6E0887' else gap_x)
            if k < len(labs) - 1:
                sl = ax.text(xx, j, '/', ha='left', va='center', fontsize=8.4, color='#111111', zorder=4)
                bb2 = sl.get_window_extent(renderer=renderer)
                xx = float(inv.transform((bb2.x1, bb2.y0))[0]) + gap_x

    # Cutoff line LAST (in front of bars & text), overshooting top & bottom cleanly
    xc = -np.log10(0.05)
    ax.plot([xc, xc], [-1.10, n - 0.10], ls='--', color='#555555', lw=0.95, clip_on=False, zorder=8)
    ax.text(xc + 0.018 * xmax, -0.82, 'FWER = 0.05', ha='left', va='center', fontsize=8.0, color='#555555', zorder=9)
    ax.plot([0.0, xmax], [n - 0.30, n - 0.30], color='#111111', lw=1.0, zorder=4)
    return _finish(fig, out_path)


def plot_pathway_perturbation(
    pathway_df: pd.DataFrame,
    top_n: int = 15,
    title: str = 'PDAC pathway perturbation (Figure 6G, Right)',
    out_path: str | Path | None = None,
):
    """Standalone Figure 6G (right) panel matching the manuscript's exact warm-beige bars,
    overlaid pathway names, uniform typography, and FWER = 0.05 cutoff."""
    pdf = pathway_df.copy()
    if 'tested' in pdf.columns:
        pdf = pdf[pdf['tested'].astype(str).str.lower().isin(('true', '1'))]
    if 'adjusted_P_maxT' in pdf.columns and 'label' not in pdf.columns:
        sort_cols = ['adjusted_P_maxT'] + (['z'] if 'z' in pdf.columns else [])
        asc = [True] + ([False] if 'z' in pdf.columns else [])
        pdf = pdf.sort_values(sort_cols, ascending=asc)
    pdf = pdf.head(top_n).reset_index(drop=True)
    n = len(pdf)
    p_vals = pdf['minus_log10_FDR'].to_numpy(float) if 'minus_log10_FDR' in pdf.columns else -np.log10(np.maximum(pdf['adjusted_P_maxT'].to_numpy(float), 1e-300))
    plbl_col = 'label' if 'label' in pdf.columns else ('term' if 'term' in pdf.columns else 'target')
    xmax, ticks = _fig6g_axis_spec(p_vals)

    fig, ax = plt.subplots(figsize=(6.4, max(4.2, 0.28 * n + 1.0)), constrained_layout=True)
    y = np.arange(n)
    ax.barh(y, p_vals, color=BEIGE, edgecolor='none', height=0.76, zorder=2)
    for j in range(n):
        ax.text(xmax * 0.015, j, str(pdf.loc[j, plbl_col]), ha='left', va='center', fontsize=8.4, color='#111111', zorder=4)

    xc = -np.log10(0.05)
    ax.plot([xc, xc], [-1.10, n - 0.10], ls='--', color='#555555', lw=0.95, clip_on=False, zorder=8)
    ax.text(xc + 0.018 * xmax, -0.82, 'FWER = 0.05', ha='left', va='center', fontsize=8.0, color='#555555', zorder=9)
    ax.plot([0.0, xmax], [n - 0.30, n - 0.30], color='#111111', lw=1.0, zorder=4)

    ax.set_xlim(0.0, xmax)
    ax.set_ylim(n - 0.25, -1.25)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    for sp_ in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis='x', length=3.5, width=0.85, colors='#111111', labelsize=8.4, pad=2.5)
    ax.set_ylabel('Pathway', fontsize=9.2, color='#111111', labelpad=6)
    ax.set_xlabel(r'$-\log_{10}(\mathrm{FWER})$', fontsize=9.2, color='#111111', labelpad=4)
    ax.set_title(title, fontsize=10.2, weight='bold', color='#111111', pad=10)
    return _finish(fig, out_path)


def _km_curve(times: np.ndarray, events: np.ndarray):
    """Pure-NumPy Kaplan–Meier survival function with Greenwood 95% confidence interval."""
    t = np.asarray(times, float)
    e = np.asarray(events, int)
    uniq = np.sort(np.unique(t[e == 1]))
    xs, ss, lo, hi = [0.0], [1.0], [1.0], [1.0]
    s, var_sum = 1.0, 0.0
    for ut in uniq:
        at_risk = int((t >= ut).sum())
        d = int(((t == ut) & (e == 1)).sum())
        if at_risk <= 0:
            continue
        s *= (1.0 - d / at_risk)
        if at_risk > d:
            var_sum += d / (at_risk * (at_risk - d))
        se = s * np.sqrt(var_sum)
        xs.append(float(ut)); ss.append(float(s))
        lo.append(float(np.clip(s - 1.96 * se, 0.0, 1.0)))
        hi.append(float(np.clip(s + 1.96 * se, 0.0, 1.0)))
    return np.array(xs), np.array(ss), np.array(lo), np.array(hi)


def plot_survival_km(
    surv_res: dict,
    oof_data: dict,
    penalizer: str = '5.0',
    title: str = 'Eight-Cohort PDAC LOCO-CV Kaplan–Meier Survival (Figure 6F)',
    out_path: str | Path | None = None,
):
    """Standalone Figure 6F panel: pooled held-out LOCO-CV Kaplan–Meier survival curve across 8 PDAC cohorts."""
    arm = surv_res['loco_common'][str(penalizer)]
    oof = oof_data['oof_cm'][str(penalizer)] if 'oof_cm' in oof_data else oof_data
    T, E, hi_mask = np.asarray(oof['T'], float), np.asarray(oof['E'], int), np.asarray(oof['oof_hi_w'], bool)

    fig, ax = plt.subplots(figsize=(5.6, 4.3), constrained_layout=True)
    for mask, col, lbl in [(hi_mask, RED, 'High-Risk'), (~hi_mask, '#7F7F7F', 'Low-Risk')]:
        xs, ss, slo, shi = _km_curve(T[mask], E[mask])
        ax.step(xs, ss, where='post', color=col, lw=2.1, label=lbl)
        ax.fill_between(xs, slo, shi, step='post', color=col, alpha=0.14)
    ax.set_xlim(0, 3000); ax.set_ylim(0.0, 1.04)
    ax.set_xlabel('Time (Day)', fontsize=9.2)
    ax.set_ylabel('Survival probability', fontsize=9.2)
    p = float(arm['p_lr_w'])
    exp = int(np.floor(np.log10(p)))
    mant = p / (10 ** exp)
    ax.text(0.45, 0.90, rf'$P = {mant:.2f} \times 10^{{{exp}}}$', transform=ax.transAxes,
            ha='center', va='top', fontsize=9.2, color='#111111')
    ax.set_title(title, fontsize=10.0, weight='bold')
    ax.legend(frameon=False, fontsize=8.6, loc='upper right')
    _style_ax(ax)
    return _finish(fig, out_path)


def plot_survival_forest(
    surv_res: dict,
    penalizer: str = '5.0',
    title: str = 'Per-Cohort & Pooled Stratified Hazard Ratios (Figure S12)',
    out_path: str | Path | None = None,
):
    """Standalone Figure S12 panel: per-cohort held-out LOCO-CV hazard ratios (95% CI) and pooled stratified HR."""
    arm = surv_res['loco_common'][str(penalizer)]
    per_c = arm['per_c']
    cohorts = [r['cohort'] for r in surv_res['cohorts']]
    labels = [f"{r['cohort']} (n={r['n']})" for r in surv_res['cohorts']] + [f"Pooled stratified (n={surv_res['n_total']})"]
    hrs = [per_c[c]['hr'] for c in cohorts] + [arm['hr_st_w']]
    los = [per_c[c]['hr_lo'] for c in cohorts] + [arm['hr_st_w_lo']]
    his = [per_c[c]['hr_hi'] for c in cohorts] + [arm['hr_st_w_hi']]
    ps = [per_c[c]['p'] for c in cohorts] + [arm['p_lr_w']]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
    ax.axvline(1.0, ls='--', color=GRAY, lw=1.0)
    for i, (hr, lo, hi, p) in enumerate(zip(hrs, los, his, ps)):
        is_pool = i == len(labels) - 1
        col = RED if is_pool else (BLUE if p < 0.05 else GRAY)
        ax.errorbar(hr, i, xerr=[[hr - lo], [hi - hr]], fmt='D' if is_pool else 'o',
                    color=col, ms=6.5 if is_pool else 5.2, lw=1.6 if is_pool else 1.2, capsize=3)
        ax.text(hi + 0.08, i, f'HR={hr:.2f}, P={p:.2e}', va='center', ha='left',
                fontsize=7.6, weight='bold' if is_pool else 'normal', color=col)
    ax.axhline(len(cohorts) - 0.5, ls=':', color='#AAAAAA', lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0.5, max(his) + 1.55)
    ax.set_xlabel('Held-out hazard ratio (95% CI)', fontsize=9)
    ax.set_title(title, fontsize=10.0, weight='bold')
    _style_ax(ax)
    return _finish(fig, out_path)
