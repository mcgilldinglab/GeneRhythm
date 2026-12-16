"""Gene-pair module recovery curves (AUROC, AUPRC, AUMCC) on simulated datasets (Fig. 3D, Fig. S3B, Fig. S4, Fig. S7A, Table S2).

Computes simulated ground-truth gene-pair module recovery curves (AUROC, AUPRC, AUMCC) so that
every benchmark metric in the manuscript is produced by the repository.

One rule for every method: pair score = negative Euclidean distance between the two genes' feature vectors, where the vector
is the exact representation consumed by that method's clustering:
  - GeneRhythm             row of the per-dimension z-scored latent (Zsc)
  - JTK_CYCLE / MetaCycle  row of the median/MAD-standardised adapter features
  - scNET                  row of the scNET gene embedding (pairs with non-embedded genes rank below all embedded pairs)
  - Oscope                 row of the precomputed Oscope sine-distance matrix
  - WGCNA                  row of the topological overlap matrix (TOM), recomputed with the run's soft-threshold power
  - scSTEM                 one-hot cluster-membership vector (unassigned genes = one group)

Metrics over all G*(G-1)/2 gene pairs:
  - AUROC: area under the receiver operating characteristic curve
  - AUPRC: average precision (step-interpolated precision-recall curve on 201 recall points)
  - AUMCC: mean Matthews correlation coefficient over a 201-point grid of top-ranked pair fraction f in [0, 1]
           (tied scores enter together as a step; MCC = 0 if undefined)
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import comparators as CP
from .core.features import SEEDS
from .model import zsc

METHODS = ['GeneRhythm', 'WGCNA', 'scSTEM', 'scNET', 'JTK_CYCLE', 'MetaCycle', 'Oscope']
FPR_GRID = np.linspace(0.0, 1.0, 201)
REC_GRID = np.linspace(0.0, 1.0, 201)
FRAC_GRID = np.linspace(0.0, 1.0, 201)
TOM_R = Path(__file__).resolve().parent / 'r' / 'wgcna_tom.R'


def neg_euclid(x: np.ndarray) -> np.ndarray:
    """Pairwise negative Euclidean distance matrix between rows of x."""
    return -squareform(pdist(np.asarray(x, float), 'euclidean'))


def pair_curves(
    score_matrix: np.ndarray,
    same_module: np.ndarray,
    iu: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Compute AUROC, AUPRC, AUMCC and 201-point curves (TPR, step precision, MCC) from a symmetric pair-score matrix."""
    if iu is None:
        iu = np.triu_indices(score_matrix.shape[0], 1)
    y = same_module[iu]
    s = score_matrix[iu]
    auroc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    tpr_g = np.interp(FPR_GRID, fpr, tpr)

    pr, rc, _ = precision_recall_curve(y, s)
    order = np.argsort(rc, kind='stable')
    rc_s, pr_s = rc[order], pr[order]
    ip = np.maximum.accumulate(pr_s[::-1])[::-1]
    pr_g = ip[np.minimum(np.searchsorted(rc_s, REC_GRID, side='left'), len(rc_s) - 1)]

    o = np.argsort(-s, kind='stable')
    ss = s[o]
    yy = y[o].astype(np.int64)
    ctp = np.cumsum(yy)
    N = len(yy)
    P = int(ctp[-1])
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True]) + 1
    kk = np.r_[0, ends]
    tp_at = np.r_[0, ctp[ends - 1]]
    want = np.floor(FRAC_GRID * N + 1e-9).astype(np.int64)
    idx = np.searchsorted(kk, want, side='right') - 1
    k_, tp = kk[idx].astype(float), tp_at[idx].astype(float)
    fp = k_ - tp
    fn = P - tp
    tn = N - P - fp
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1.0), 0.0)
    return dict(auroc=auroc, auprc=auprc, aumcc=float(mcc.mean())), tpr_g, pr_g, mcc


def score_simulation_dataset(
    unit_dir: str | Path,
    model_seed: int,
    truth_by_gene: pd.Series,
    design: str,
    sim_seed: int,
    tmp_dir: Optional[str | Path] = None,
) -> Tuple[List[dict], Dict[str, np.ndarray]]:
    """Evaluate all seven methods on a single finished simulation unit directory."""
    sd = Path(unit_dir)
    tmp = Path(tmp_dir or os.environ.get('SLURM_TMPDIR', tempfile.mkdtemp()))
    tmp.mkdir(parents=True, exist_ok=True)
    RL = CP._import_ref()[1]

    a = np.load(sd / 'inputs.npz', allow_pickle=True)
    genes = a['genes'].astype(str)
    xe = a['matrix'].astype(float)
    n = len(genes)
    truth = truth_by_gene.loc[genes].to_numpy()
    same = truth[:, None] == truth[None, :]
    iu = np.triu_indices(n, 1)

    B = sd / 'baselines'
    rc = B / 'rhythm_cache'
    feats = {'GeneRhythm': zsc(np.load(sd / f'models/seed_{model_seed}/native.npy')[0])}
    jt = pd.read_csv(rc / 'jtk_cycle_adapter_features.csv')
    mt = pd.read_csv(rc / 'metacycle_adapter_features.csv')
    assert (jt.iloc[:, 0].astype(str).to_numpy() == genes).all()
    assert (mt.iloc[:, 0].astype(str).to_numpy() == genes).all()
    if not (rc / 'JTK_RESOURCE_NA.json').exists():
        feats['JTK_CYCLE'] = RL.standardize_columns(jt.iloc[:, 1:].to_numpy())
    feats['MetaCycle'] = RL.standardize_columns(mt.iloc[:, 1:].to_numpy())
    sims = {m: neg_euclid(v) for m, v in feats.items()}

    # scNET: negative Euclidean distance on embedded genes; pairs involving non-embedded genes rank last
    emb = np.load(B / f'seed_{model_seed}/scNET/scnet_gene_embedding.npy')
    en = pd.read_csv(B / f'seed_{model_seed}/scNET/scnet_embedded_feature_clusters.tsv', sep='\t').feature.astype(str).to_numpy()
    assert emb.shape[0] == len(en)
    keep = np.isin(en, genes)
    emb, en = emb[keep], en[keep]
    ep = pd.Series(np.arange(n), index=genes).loc[en].to_numpy()
    blk = neg_euclid(emb)
    M_ = np.full((n, n), blk.min() - 1.0)
    M_[np.ix_(ep, ep)] = blk
    sims['scNET'] = M_
    scnet_embedded = len(en)

    # Oscope: negative Euclidean distance between rows of the Oscope sine-distance matrix
    od = pd.read_csv(rc / 'oscope_distance.csv.gz')
    assert (od.columns.astype(str).to_numpy() == genes).all()
    sims['Oscope'] = neg_euclid(od.to_numpy(float))

    # WGCNA: negative Euclidean distance between rows of the TOM (exact run soft power)
    pw = json.loads((B / f'seed_{model_seed}/WGCNA/wgcna_diagnostics.json').read_text())['soft_threshold_power']
    tin = tmp / f'w_{design}_{sim_seed}.tsv'
    tb = tmp / f'w_{design}_{sim_seed}.bin'
    tg = tmp / f'w_{design}_{sim_seed}.txt'
    t = pd.DataFrame(xe, columns=[f'obs_{i + 1}' for i in range(xe.shape[1])])
    t.insert(0, 'feature', genes)
    t.to_csv(tin, sep='\t', index=False)
    subprocess.run(['Rscript', str(TOM_R), str(tin), str(pw), str(tb), str(tg)], check=True)
    gg = np.array(Path(tg).read_text().split())
    m_tom = len(gg)
    tom = np.fromfile(tb, dtype=np.float32).reshape(m_tom, m_tom).astype(float)
    pos = pd.Series(np.arange(n), index=genes).loc[gg].to_numpy()
    W = np.zeros((n, n))
    W[np.ix_(pos, pos)] = tom
    sims['WGCNA'] = neg_euclid(W)

    # scSTEM: negative Euclidean distance between one-hot cluster membership vectors
    st = (
        pd.read_csv(B / f'scstem_out/seed_{model_seed}/assignments.tsv', sep='\t')
        .fillna('unassigned')
        .set_index('gene')
        .reindex(genes)
        .fillna('unassigned')
        .iloc[:, 0]
        .astype(str)
        .to_numpy()
    )
    sims['scSTEM'] = neg_euclid(pd.get_dummies(st).to_numpy(float))

    rows, grids = [], {}
    for mth in METHODS:
        if mth not in sims:
            continue
        r, tg_, pg_, mc = pair_curves(sims[mth], same, iu)
        rows.append(
            dict(
                design=design,
                simulation_seed=int(sim_seed),
                seed=int(model_seed),
                method=mth,
                **r,
                wgcna_power=pw if mth == 'WGCNA' else np.nan,
                genes_in_tom=m_tom if mth == 'WGCNA' else np.nan,
                scnet_embedded=scnet_embedded if mth == 'scNET' else np.nan,
            )
        )
        grids[f'{design}|{sim_seed}|{mth}'] = np.concatenate([tg_, pg_, mc])
    return rows, grids


def summarize_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-metric means, ranks, paired one-sided t-test and Wilcoxon P-values vs best comparator."""
    srows = []
    for met in ('auroc', 'auprc', 'aumcc'):
        w = df.pivot_table(index=['design', 'simulation_seed'], columns='method', values=met)
        ext = [m for m in METHODS[1:] if m in w]
        best = max(ext, key=lambda m: w[m].mean())
        srows.append(
            dict(
                metric=met,
                GeneRhythm_mean=float(w.GeneRhythm.mean()),
                best_comparator=best,
                best_mean=float(w[best].mean()),
                rank=1 + sum(w[m].mean() > w.GeneRhythm.mean() for m in ext),
                paired_t_p=float(stats.ttest_rel(w.GeneRhythm, w[best], alternative='greater').pvalue),
                paired_wilcoxon_p=float(stats.wilcoxon(w.GeneRhythm, w[best], alternative='greater').pvalue),
                **{f'mean_{m}': float(w[m].mean()) for m in ext},
            )
        )
    return pd.DataFrame(srows)


def evaluate_simulations(
    sim_root: str | Path,
    out_dir: str | Path,
    designs: Sequence[Tuple[str, str]] = (('sim', 'pseudotime'), ('sim_rt', 'realtime')),
    sim_seeds: Sequence[int] = tuple(range(8101, 8111)),
    model_seeds: Sequence[int] = tuple(SEEDS),
    truth_loader=None,
    panel_genes: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run gene-pair curve evaluation across all simulated datasets and write Pair_Curve_{Scores,Summary}.tsv & Grids.npz."""
    root = Path(sim_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if truth_loader is None or panel_genes is None:
        from datasets import sim as SIM
        truth_loader = truth_loader or SIM.truth
        panel_genes = panel_genes if panel_genes is not None else pd.read_csv(SIM.PANEL, sep='\t').gene.astype(str)

    all_rows: List[dict] = []
    all_grids: Dict[str, np.ndarray] = {}
    for subdir, tag in designs:
        for sim_seed, model_seed in zip(sim_seeds, model_seeds):
            truth_s = pd.Series(truth_loader(sim_seed), index=panel_genes)
            rows, grids = score_simulation_dataset(root / subdir / f'seed_{sim_seed}', model_seed, truth_s, tag, sim_seed)
            all_rows.extend(rows)
            all_grids.update(grids)
            print(tag, sim_seed, 'done', flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / 'Pair_Curve_Scores.tsv', sep='\t', index=False)
    np.savez_compressed(
        out / 'Pair_Curve_Grids.npz',
        fpr=FPR_GRID,
        recall=REC_GRID,
        frac=FRAC_GRID,
        keys=np.array(list(all_grids)),
        values=np.stack(list(all_grids.values())),
    )
    summary = summarize_scores(df)
    summary.to_csv(out / 'Pair_Curve_Summary.tsv', sep='\t', index=False)
    return df, summary
