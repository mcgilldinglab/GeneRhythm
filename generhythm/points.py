"""Curve points of the three data types. Every builder returns, per group, (rows, point, coord):
rows = global cell rows, point = point index of each row, coord = coordinate of each point (increasing).

  pseudotime  Monocle3 (verbatim R scripts, one graph per group, use_partition = F) -> per donor the most-cells root-to-leaf path
              (ALL path nodes) -> pieces (2-98 % trim, >= 100 cells, 10 equal-count pieces, median centre, rescaled 0-1) ->
              pooled by piece number; coordinate = mean rescaled centre over the cells of BOTH groups (rs_core.RankSwap.__init__).
  real time   observed sampling times as points (no binning); coordinate = time; pooled curves keep only times observed in >= 2
              individuals of the group (`times_in_two_individuals`).
  spatial     10 equally spaced collection points per line, 100 nearest eligible spots each (approved exception), coordinate k/9.
"""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.metrics import pairwise_distances

from .core import rankswap as RS

R_DIR = Path(__file__).resolve().parent / 'r'
NPOINTS = RS.NPOINTS
HALVES_SEED = 300


# ----------------------------------------------------------------------------------------------- pseudotime
def write_monocle_inputs(task, group, X_log_sub, cell_ids, features):
    """Export matrix/cell/gene files and Monocle3 helper script for a group.
    Genes are supplied in input file order with single-threaded execution for deterministic
    Monocle3 principal-graph reconstruction."""
    task = Path(task)
    inp = task / f'groups/{group}/inputs'; tr = task / f'groups/{group}/trajectory'
    inp.mkdir(parents=True, exist_ok=True); tr.mkdir(parents=True, exist_ok=True)
    sio.mmwrite(str(inp / 'pooled.mtx'), X_log_sub.T.tocsr().astype(np.float64))
    pd.DataFrame({'cell_id': cell_ids, 'time_point': 1}).to_csv(inp / 'cells.csv', index=False)
    pd.DataFrame({'gene_id': features}).to_csv(inp / 'genes.csv', index=False)
    (task / 'trajectory_group.R').write_bytes((R_DIR / 'trajectory_group.R').read_bytes())


def run_monocle(task, group):
    """Rscript run_monocle_group_nopart.R <task> <group> (Monocle3 1.3.1, seed 20261117; R_LIBS_USER set by the caller).
    Single BLAS/OpenMP thread ensures deterministic Monocle3 principal-graph reconstruction."""
    import os
    n = os.environ.get('GR_MONOCLE_THREADS', '1')   # 1 = the rule; other values only for sensitivity tests
    env = dict(os.environ, OMP_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n, MKL_NUM_THREADS=n)
    subprocess.run(['Rscript', str(R_DIR / 'run_monocle_group_nopart.R'), str(task), group], check=True, env=env)


def pseudotime_group(tdir, row_of_cell, donor_of_row, donor_key=None):
    """Per-donor dominant trajectory path with finite pseudotime and piece assignment.
    Returns ((rows, pos, rel), audit) in the permutation engine input format. Donors are
    concatenated in sorted order (with optional donor_key, e.g. natural order T1..T10)."""
    tdir = Path(tdir)
    cm = pd.read_csv(tdir / 'cell_monocle.tsv', sep='\t')
    full = pd.read_csv(tdir / 'root_to_leaf_paths.tsv', sep='\t')
    fpaths = {int(p_): set(s_.milestone.astype(str)) for p_, s_ in full.groupby('path')}
    ms = cm.milestone.astype(str).to_numpy()
    tcell = pd.to_numeric(cm.pseudotime, errors='coerce').to_numpy(float)
    g = row_of_cell[cm.cell_id.astype(str)].to_numpy()
    dn = donor_of_row[g]
    rows, pos, rel, aud = [], [], [], []
    for d in sorted(set(dn), key=donor_key):
        ix = np.flatnonzero(dn == d)
        path, on = RS.most_cells_path(ix, ms, fpaths)
        on = on[np.isfinite(tcell[on])]
        res = RS.pieces(on, tcell)
        aud.append(dict(donor=d, cells=int(len(ix)), paths=len(fpaths), path=int(path),
                        cells_on_path=int(len(on)), cells_used=int(len(res[0])) if res else 0))
        if res:
            rows.append(g[res[0]]); pos.append(res[1]); rel.append(res[2])
    return (np.concatenate(rows), np.concatenate(pos), np.concatenate(rel)), aud


def pooled_pieces(groups):
    """rs_core input [(rows, pos, rel)] -> [(rows, point, coord)]; coord = mean rescaled centre per piece over BOTH groups
    (the lines of rs_core.RankSwap.__init__ that define self.coord)."""
    t = np.concatenate([g[1] for g in groups]); rc = np.concatenate([g[2] for g in groups])
    b_ = np.clip((t * NPOINTS).astype(int), 0, NPOINTS - 1)
    cu = np.array([rc[b_ == b].mean() for b in range(NPOINTS)])
    assert (np.diff(cu) > 0).all() and abs(cu[0]) < 1e-12 and abs(cu[-1] - 1) < 1e-12
    return [(g[0], np.clip((g[1] * NPOINTS).astype(int), 0, NPOINTS - 1), cu) for g in groups]


def donor_pieces(groups):
    """Per-individual pseudotime profiles: [(donor_rows, point, own rescaled centres)] for every donor of the given groups."""
    out = []
    for rows, pos, rel, donor in groups:
        b = np.clip((pos * NPOINTS).astype(int), 0, NPOINTS - 1)
        for d in sorted(set(donor)):
            m = donor == d
            out.append((d, rows[m], b[m], np.array([rel[m][b[m] == k][0] for k in range(NPOINTS)])))
    return out


# ----------------------------------------------------------------------------------------------- real time
def times_in_two_individuals(time, individual):
    """Sampling times observed in >= 2 individuals (applied to every group whose curve pools several individuals)."""
    df = pd.DataFrame({'t': time, 'i': individual}).drop_duplicates()
    n = df.groupby('t').i.nunique()
    return np.sort(n.index[n >= 2].to_numpy(float))


def realtime_group(rows, time):
    """Observed sampling times as points: (rows, point index, times)."""
    times = np.unique(np.asarray(time, float))
    return rows, np.searchsorted(times, time), times


# ----------------------------------------------------------------------------------------------- spatial (approved exception)
SPATIAL_NPTS, SPATIAL_WIN = 10, 100


def spatial_windows(start, end, xy, eligible):
    """windows() of 01_spatial_keepribo.py (NPTS = 10, WIN = 100): rows and point index; coordinate = k / 9."""
    c = np.asarray(start) + np.linspace(0, 1, SPATIAL_NPTS)[:, None] * (np.asarray(end) - np.asarray(start))
    nn = eligible[np.argsort(pairwise_distances(c, xy[eligible]), axis=1, kind='stable')[:, :SPATIAL_WIN]]
    return nn.ravel(), np.repeat(np.arange(SPATIAL_NPTS), SPATIAL_WIN), np.arange(SPATIAL_NPTS) / (SPATIAL_NPTS - 1)


# ----------------------------------------------------------------------------------------------- random-half controls
def random_halves(units_by_condition):
    """Controls: one condition's units (cells / spots) split at random into halves, rng(300), control condition first
    (01_prep_arsenic_keepribo.py and 01_spatial_keepribo.py). Input: [('ctl', units), ('case', units)]."""
    rng = np.random.default_rng(HALVES_SEED)
    out = {}
    for label, units in units_by_condition:
        idx = rng.permutation(np.asarray(units))
        out[label] = (np.sort(idx[:len(idx) // 2]), np.sort(idx[len(idx) // 2:]))
    return out


def unique_aliases(symbols, ids):
    """Graph aliases for ID-named genes (04_neural_keepribo_prep.py): symbol, or the ID where the symbol is duplicated."""
    aliases = np.asarray(symbols).astype(str).copy(); dup = pd.Series(aliases).duplicated(keep=False).to_numpy()
    aliases[dup] = np.asarray(ids).astype(str)[dup]
    return aliases
