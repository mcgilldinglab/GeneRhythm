"""Model inputs: unified feature builder for clustering and perturbation tasks:

  profiles     list of curves; each = (rows of the cells that form it, point index of each row, point coordinate rescaled 0-1)
  curve        mean log1p per point (`core.features.bin_means`, >= 5 cells per point)
  genes        in their ORIGINAL input order
  time block   FrozenUnifiedV3.apply (10 points -> the 10 values, otherwise PCHIP to linspace(0,1,10), clip >= 0)
  freq block   FrozenUnifiedV3 (raw_cwt, frozen reference fitted over all profiles of the dataset)
  cell block   RAW projection E of each gene on a 100-D cell-PCA basis FITTED on the union of the curve cells of all profiles and
               projected on each profile's own curve cells (null input = RAW_NULLS)
  graph curves PCHIP of the curve points to linspace(0,1,10), clip >= 0 (edge weights of build_coexp_ppi_operator)
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

from .core.features import GRID, PERIODS, FrozenUnifiedV3, bin_means, fit_cell_pca_basis, group_cell_pca, reliability


def union_rows(profiles):
    """Union of the curve cells of all profiles, in first-occurrence order (single profile: its own pooled-piece order)."""
    allr = np.concatenate([p[0] for p in profiles])
    _, first = np.unique(allr, return_index=True)
    return allr[np.sort(first)]


def rescale(coord):
    coord = np.asarray(coord, float)
    return (coord - coord[0]) / (coord[-1] - coord[0])


def build(X, profiles, labels):
    """X: cells x genes log1p (float64 recommended); profiles: [(rows, point, coord)]. Returns (arrays dict, fitted extractor, basis)."""
    U_rows = union_rows(profiles)
    pos = {int(r): i for i, r in enumerate(U_rows)}
    XU = X[U_rows]
    U_scaled, evr = fit_cell_pca_basis(XU, n_components=100, seed=0)
    curves, coords, E = [], [], []
    for rows, point, coord in profiles:
        K = len(coord)
        curves.append(bin_means(X, rows, point, K))
        coords.append(rescale(coord))
        E.append(group_cell_pca(XU, np.array([pos[int(r)] for r in rows]), U_scaled))
    fz = FrozenUnifiedV3().fit(list(zip(curves, coords, E)))
    blocks = [fz.apply(m, u, e) for m, u, e in zip(curves, coords, E)]
    grid_curves = np.stack([np.maximum(PchipInterpolator(u, m, axis=1)(GRID), 0.0) for m, u in zip(curves, coords)])
    out = dict(profiles=np.array(labels), time=np.stack([b[0] for b in blocks]), frequency=np.stack([b[1] for b in blocks]),
               cell=np.stack(E).astype(np.float32), curves=grid_curves, reliability=reliability(), periods=PERIODS, grid=GRID,
               basis_cells=U_rows, basis_evr=evr, **fz.state())
    for i, (m, u) in enumerate(zip(curves, coords)):
        out[f'points_{i}'] = m; out[f'coord_{i}'] = u
    return out, fz, (U_rows, U_scaled, XU, pos)


def project(X, rows, basis):
    """Raw cell block of any cell set inside the basis cells (perturbation scoring pairs / shuffles)."""
    U_rows, U_scaled, XU, pos = basis
    return group_cell_pca(XU, np.array([pos[int(r)] for r in rows]), U_scaled)
