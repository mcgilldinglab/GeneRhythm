"""Pairwise time-domain vs frequency-domain gene concordance analysis (Figs. S1-S2, Table S1).

directly to generhythm.core.wavelet.{raw_cwt, morlet_boundary_reliability}.

Definitions:
  - eligibility : expressed (> 1e-8) at >= 60% of observed points, >= 4 distinct values, non-zero spectrum, non-constant
  - time r      : Pearson correlation of observed temporal profiles; two-sided t-test with n - 2 df
  - frequency r : Pearson correlation of coverage-weighted normalized wavelet power spectra across the 10 period bins
                  (power = |raw_cwt|^2, weighted by boundary reliability over the grid, normalized to sum 1); nominal P (8 df)
  - complex r   : Pearson correlation of reliability-masked signed complex model inputs (2*model_grid - 1) * reliability
                  over entries with reliability > 0
  - region      : time P > 0.05 and frequency r >= 0.9 (strict region additionally requires complex r >= 0.9)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse, stats

from .core.features import GRID, PERIODS
from .core.wavelet import morlet_boundary_reliability, raw_cwt

WAVELET = 'cmor2.0-1.0'
MIN_COVERAGE = 0.5


def compute_spectrum(
    curves: np.ndarray,
    times: np.ndarray,
    grid: np.ndarray = GRID,
    periods: np.ndarray = PERIODS,
    reliability: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-gene reliability-weighted normalized power spectra over the period axis.

    Returns (normalized_spectrum (G, P), total_power (G,), raw_power (G, P, T)).
    """
    x = np.asarray(curves, float)
    t = np.asarray(times, float)
    g = np.asarray(grid, float)
    per = np.asarray(periods, float)
    if reliability is None:
        rel, _ = morlet_boundary_reliability(g, per, WAVELET, minimum_coverage=MIN_COVERAGE)
    else:
        rel = np.asarray(reliability, float)
    coef = raw_cwt(x[None], t, g, per)[0]
    pw = np.abs(coef) ** 2
    s = (pw * rel[None]).sum(2) / np.maximum(rel.sum(1)[None], 1e-12)
    tot = s.sum(1)
    spec = s / np.maximum(tot[:, None], 1e-300)
    return spec, tot, pw


def evaluate_gene_pairs(
    genes: Sequence[str],
    curves: np.ndarray,
    times: np.ndarray,
    grid: np.ndarray = GRID,
    periods: np.ndarray = PERIODS,
    reliability: Optional[np.ndarray] = None,
    model_grid: Optional[np.ndarray] = None,
    stored_spectrum: Optional[np.ndarray] = None,
    selected_pair: Optional[Tuple[str, str]] = None,
    ppi: Optional[sparse.spmatrix] = None,
    pathway_membership: Optional[Dict[str, set]] = None,
    pathway_sizes: Optional[Dict[str, int]] = None,
) -> Tuple[dict, pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluate all eligible gene pairs for time-domain vs frequency-domain similarity."""
    genes = np.asarray(genes, dtype=str)
    x = np.asarray(curves, float)
    t = np.asarray(times, float)
    g = np.asarray(grid, float)
    per = np.asarray(periods, float)
    if reliability is None:
        rel, _ = morlet_boundary_reliability(g, per, WAVELET, minimum_coverage=MIN_COVERAGE)
    else:
        rel = np.asarray(reliability, float)

    spec, tot, _ = compute_spectrum(x, t, g, per, reliability=rel)
    live = tot > 0
    dev = float(np.abs(spec[live] - stored_spectrum[live]).max()) if stored_spectrum is not None else 0.0
    same_def = dev < 1e-4
    if stored_spectrum is not None and same_def:
        spec = np.asarray(stored_spectrum, float)

    ok = (
        ((x > 1e-8).mean(1) >= 0.6)
        & (np.array([len(np.unique(np.round(r, 10))) for r in x]) >= 4)
        & (tot > 0)
        & (x.std(1) > 0)
    )
    idx = np.flatnonzero(ok)
    n = x.shape[1]
    rt = np.corrcoef(x[idx])
    rf = np.corrcoef(spec[idx])
    ii, jj = np.triu_indices(len(idx), 1)
    a, f = rt[ii, jj], rf[ii, jj]

    if model_grid is not None:
        mg = np.asarray(model_grid, float)
        sg = ((2.0 * mg - 1.0) * rel[None, None])[idx][:, :, rel > 0].reshape(len(idx), -1)
        rc = np.corrcoef(sg)
        c = rc[ii, jj]
    else:
        c = np.full_like(f, np.nan)

    pt = 2.0 * stats.t.sf(np.abs(a) * np.sqrt((n - 2) / np.maximum(1.0 - a ** 2, 1e-300)), n - 2)
    pf = 2.0 * stats.t.sf(np.abs(f) * np.sqrt(8.0 / np.maximum(1.0 - f ** 2, 1e-300)), 8)
    t_crit = float(stats.t.ppf(0.975, n - 2))
    rcrit = float(t_crit / np.sqrt(n - 2 + t_crit ** 2))

    fs = np.sort(f)
    bgp = 1.0 - np.searchsorted(fs, f, side='left') / len(fs)
    lo = pt > 0.05
    fl = np.sort(f[lo])
    bgl = 1.0 - np.searchsorted(fl, f, side='left') / max(len(fl), 1)
    region = lo & (f >= 0.9)
    strict = region & (c >= 0.9) if model_grid is not None else np.zeros_like(region)

    sel = None
    if selected_pair is not None:
        g1, g2 = selected_pair
        gi = {nm: k for k, nm in enumerate(genes)}
        e1, e2 = bool(ok[gi[g1]]), bool(ok[gi[g2]])
        sel = dict(
            gene1=g1,
            gene2=g2,
            eligible1=e1,
            eligible2=e2,
            time_r=float(np.corrcoef(x[gi[g1]], x[gi[g2]])[0, 1]),
            freq_r=float(np.corrcoef(spec[gi[g1]], spec[gi[g2]])[0, 1]),
        )
        if e1 and e2:
            pos = {nm: k for k, nm in enumerate(genes[idx])}
            u, v = sorted((pos[g1], pos[g2]))
            q = np.flatnonzero((ii == u) & (jj == v))[0]
            sel.update(
                time_p=float(pt[q]),
                freq_p=float(pf[q]),
                complex_r=float(c[q]),
                in_region=bool(region[q]),
                background_p=float(bgp[q]),
                background_p_time_low=float(bgl[q]),
            )

    if ppi is not None:
        ppi = (ppi + ppi.T).tocsr()
    mem = pathway_membership or {}
    psizes = pathway_sizes or {}

    rec = []
    for q in np.flatnonzero(region):
        u, v = idx[ii[q]], idx[jj[q]]
        sh = sorted(mem.get(genes[u].upper(), set()) & mem.get(genes[v].upper(), set()), key=lambda k: psizes.get(k, 0))
        rec.append(
            dict(
                gene1=genes[u],
                gene2=genes[v],
                n_points=int(n),
                time_r=float(a[q]),
                time_p=float(pt[q]),
                freq_r=float(f[q]),
                freq_p_nominal=float(pf[q]),
                complex_r=float(c[q]),
                complex_r_ge_0_9=bool(c[q] >= 0.9) if np.isfinite(c[q]) else False,
                background_p=float(bgp[q]),
                background_p_time_low=float(bgl[q]),
                ppi_edge=(bool(ppi[u, v] != 0) if ppi is not None else np.nan),
                n_shared_terms=len(sh),
                expressed1=float((x[u] > 1e-8).mean()),
                expressed2=float((x[v] > 1e-8).mean()),
                mean1=float(x[u].mean()),
                mean2=float(x[v].mean()),
                shared_terms_smallest3=' | '.join(f'{k} ({psizes.get(k, 0)})' for k in sh[:3]),
            )
        )
    table = pd.DataFrame(rec)
    if len(table):
        keys = (['ppi_edge'] if ppi is not None else []) + ['complex_r_ge_0_9', 'n_shared_terms', 'freq_r']
        table = table.sort_values(keys, ascending=False).reset_index(drop=True)

    summary = dict(
        n_points=int(n),
        genes=int(len(x)),
        eligible_genes=int(len(idx)),
        eligible_pairs=int(len(a)),
        time_ns_pairs=int(lo.sum()),
        time_r_crit=rcrit,
        freq_r_median=float(np.median(f)),
        freq_r_ge_0_9=int((f >= 0.9).sum()),
        region_pairs=int(region.sum()),
        region_share_of_eligible=float(region.mean()),
        region_share_of_time_ns=float(region.sum() / max(lo.sum(), 1)),
        region_complex_ge_0_9=int(strict.sum()),
        region_complex_share=float(strict.mean()),
        region_with_shared_terms=int((table.n_shared_terms > 0).sum()) if len(table) else 0,
        region_with_ppi=(int(table.ppi_edge.sum()) if (ppi is not None and len(table)) else None),
        spectrum_check_max_abs_diff=dev,
        spectrum_definition_same=same_def,
        selected=sel,
    )
    arrays = dict(time_r=a.astype(np.float32), freq_r=f.astype(np.float32), complex_r=c.astype(np.float32))
    return summary, table, arrays


def evaluate_evidence_npz(
    evidence_npz: str | Path,
    out_dir: str | Path,
    tag: str,
    selected_pair: Optional[Tuple[str, str]] = None,
    ppi_npz: Optional[str | Path] = None,
) -> dict:
    """Load an evidence.npz bundle (genes, x, times, time, periods, reliability, model_grid, spectrum), run pair analysis, and save."""
    z = np.load(evidence_npz, allow_pickle=True)
    ppi = None
    if ppi_npz is not None:
        pz = np.load(ppi_npz)
        ppi = sparse.csr_matrix((pz['data'], pz['indices'], pz['indptr']), shape=tuple(pz['shape']))
    summary, table, arrays = evaluate_gene_pairs(
        genes=z['genes'].astype(str),
        curves=z['x'].astype(float),
        times=np.asarray(z['times'], float),
        grid=z['time'].astype(float),
        periods=z['periods'].astype(float),
        reliability=z['reliability'].astype(float),
        model_grid=z['model_grid'].astype(float) if 'model_grid' in z else None,
        stored_spectrum=z['spectrum'].astype(float) if 'spectrum' in z else None,
        selected_pair=selected_pair,
        ppi=ppi,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f'candidate_pairs_{tag}.tsv', sep='\t', index=False, float_format='%.6g')
    np.savez_compressed(out / f'pairs_{tag}.npz', **arrays)
    (out / f'summary_{tag}.json').write_text(json.dumps(summary, indent=1))
    return summary
