"""Simulated real time-series benchmark datasets (Figure 3D & Figure S4A-S4C).

Uses the same 10 simulated count matrices as ``datasets.sim`` (seeds ``8101``--``8110``) with cells
grouped into 10 consecutive observed sampling times along true progression rather than inferred pseudotime.
"""
import os

import numpy as np
import pandas as pd

from . import DATA, require_file, sim as _sim


def load(seed=None):
    seed = int(seed if seed is not None else os.environ.get('GR_SIM_SEED', 8101))
    D = _sim.load(seed)
    sim_dir = DATA / 'simulations'
    ct_candidates = [
        sim_dir / f'sim_{seed}_cell_truth.tsv',
        sim_dir / f'sim_{seed}_PPI_associated/HIDDEN_Cell_Truth.tsv',
    ]
    ct_path = next((p for p in ct_candidates if p.exists()), ct_candidates[0])
    ct = pd.read_csv(require_file(ct_path, 'sim_rt'), sep='\t').set_index('cell_id').loc[D['obs'].index]
    order = np.argsort(ct['ordered_observation_index'].to_numpy(int), kind='stable')
    time = np.empty(len(ct), dtype=float)
    for k, ix in enumerate(np.array_split(order, 10)):
        time[ix] = float(k)
    D['obs'] = D['obs'].assign(time=time)
    return D
