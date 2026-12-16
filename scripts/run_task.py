"""Modular command-line task runner for GeneRhythm.

Training, clustering, and perturbation are decoupled into independent steps:

  drg             <dataset> <out>                       Differential rhythm analysis (real time, pseudotime, spatial, or multiome)
  inputs          <dataset> <out>                       Prepare model inputs (inputs.npz, graph_S.npz) for clustering
  train           <unit_dir> [--seeds 11,17,...]        Train LightGCN-VAE checkpoints & latent embeddings only (GPU)
  cluster         <unit_dir>                            Cluster genes in trained latent space & evaluate metrics
  perturb_prepare <dataset> <out> --design group        Prepare perturbation inputs & cell-label permutation nulls (CPU)
  perturb         <dataset> <out>                       Run exact one-hop knockout perturbation on trained models (GPU)
  comparator_inputs <dataset> <out>                     Prepare inputs for comparator methods
  comparator      rhythm|scstem|seed|score <unit_dir>   Run and score clustering comparators
  sim_curves      <sim_root> <out>                      Compute 20-dataset simulation AUROC / AUPRC / AUMCC curves
  gene_pairs      <evidence_npz> <out>                  Time- vs. frequency-domain pairwise gene concordance
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from generhythm import enrichment as EN, pipelines as PL

TIME_TYPE = {
    't2d': 'pseudotime', 'neural': 'pseudotime', 'pdac': 'pseudotime', 'arsenic': 'pseudotime',
    'allen_covid': 'realtime', 'nasal': 'realtime', 't1d': 'realtime', 'spatial_libd': 'spatial',
    'sim_rt': 'realtime', 'sim': 'pseudotime', 'stephenson': 'realtime', 'placenta': 'realtime',
}


def arsenic_drg(out: Path):
    ds = importlib.import_module('datasets.arsenic')
    D = ds.load()
    R, A = D['rna'], D['atac']
    rna = PL.drg_pseudotime(R, out / 'rna', out / 'work')
    atac = PL.drg_pseudotime(A, out / 'atac', out / 'work_atac', trajectory_from=out / 'work')
    feat_s = pd.read_csv(out / 'atac/features.tsv', sep='\t')['feature'].astype(str)
    parts = feat_s.str.extract(r'^(?P<chr>[^:]+):(?P<start>\d+)-(?P<end>\d+)$')
    peaks = pd.DataFrame({'feature': feat_s, 'chr': parts['chr'], 'start': parts['start'].astype(int), 'end': parts['end'].astype(int)})
    ann = EN.annotate_peaks(peaks, A['gtf']).set_index('feature')
    ann.to_csv(out / 'atac/peak_annotation.tsv', sep='\t')
    links = EN.link50(ann)
    tb_r = pd.read_csv(out / 'rna/per_feature__main.tsv', sep='\t')
    de_r = pd.read_csv(out / 'rna/DE_wilcoxon.tsv', sep='\t')
    ep = R['endpoint']
    only_a = pd.read_csv(out / 'atac/frequency_only.tsv', sep='\t').feature.tolist()
    pr = EN.primed(
        only_a, links,
        set(tb_r.gene[tb_r[ep + '__p'].notna()]),
        set(tb_r.gene[tb_r[ep + '__bh'] < 0.05]),
        set(de_r.names[de_r.pvals_adj < 0.05].astype(str)),
    )
    pd.DataFrame({'gene': list(pr), 'peak': list(pr.values())}).to_csv(out / 'primed_genes.tsv', sep='\t', index=False)
    linked = sorted({g for p in only_a for g in links.get(p, [])})
    pd.DataFrame({'gene': linked}).to_csv(out / 'frequency_only_peaks_linked_genes.tsv', sep='\t', index=False)
    (out / 'Summary.json').write_text(json.dumps(dict(rna=rna, atac=atac, primed=len(pr), linked_genes=len(linked)), indent=1, default=str))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='GeneRhythm modular task runner.')
    ap.add_argument('task', choices=[
        'drg', 'inputs', 'train', 'cluster', 'perturb_prepare', 'perturb',
        'comparator_inputs', 'comparator', 'sim_curves', 'gene_pairs',
    ])
    ap.add_argument('target')
    ap.add_argument('out', nargs='?')
    ap.add_argument('--design', choices=['group', 'individual'], default='group')
    ap.add_argument('--seed-index')
    ap.add_argument('--species', choices=['human', 'mouse'])
    ap.add_argument('--seeds', help='Comma-separated seed list for train (default: all 10 fixed seeds)')
    ap.add_argument('--tag', default='dataset')
    ap.add_argument('--pair', help='Optional selected gene pair G1,G2 for gene_pairs')
    ap.add_argument('--ppi-npz', help='Optional PPI sparse matrix npz for gene_pairs')
    a = ap.parse_args()
    out = Path(a.out) if a.out else None

    if a.task == 'train':
        seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else None
        PL.train_model(Path(a.target), seeds=seeds)
        print(f'Trained LightGCN-VAE checkpoints saved under {Path(a.target) / "models"}')
        sys.exit()

    if a.task == 'cluster':
        scores = PL.cluster_genes(Path(a.target))
        print(scores.groupby('latent')[['k', 'CH_z', 'DB_z', 'coexpression_z']].mean().round(3))
        sys.exit()

    if a.task == 'perturb':
        ds = importlib.import_module(f'datasets.{a.target}')
        tables = PL.run_perturbation(out, ds.families)
        print({fam: int((tb.adjusted_P_maxT < 0.05).sum()) for fam, tb in tables.items()})
        sys.exit()

    if a.task == 'sim_curves':
        from generhythm import sim_curves as SC
        _, summary = SC.evaluate_simulations(Path(a.target), out)
        print(summary.round(4).to_string(index=False))
        sys.exit()

    if a.task == 'gene_pairs':
        from generhythm import gene_pairs as GP
        pair = tuple(a.pair.split(',')) if a.pair else None
        res = GP.evaluate_evidence_npz(Path(a.target), out, tag=a.tag, selected_pair=pair, ppi_npz=a.ppi_npz)
        print(json.dumps(res, indent=1, default=str))
        sys.exit()

    if a.task == 'comparator':
        from generhythm import comparators as CP
        u = Path(a.out)
        {
            'rhythm': lambda: CP.rhythm(u),
            'scstem': lambda: CP.scstem(u),
            'seed': lambda: [CP.seed(u, i, a.species) for i in (range(10) if a.seed_index == 'all' else [int(a.seed_index)])],
            'score': lambda: print(CP.score(u).pivot_table(index='metric', columns='method', values='value').round(3)),
        }[a.target]()
        sys.exit()

    if a.task == 'drg' and a.target == 'arsenic':
        arsenic_drg(out)
        sys.exit()

    ds = importlib.import_module(f'datasets.{a.target}')
    D = ds.load()
    tt = TIME_TYPE[a.target]
    if a.task == 'drg':
        res = {
            'pseudotime': lambda: PL.drg_pseudotime(D, out, out / 'work'),
            'realtime': lambda: PL.drg_realtime(D, out),
            'spatial': lambda: PL.drg_spatial(D, out),
        }[tt]()
    elif a.task == 'inputs':
        res = PL.model_inputs(D, out, out / 'work', tt)
    elif a.task == 'comparator_inputs':
        res = PL.comparator_inputs(D, out, out / 'work', tt)
    elif a.task == 'perturb_prepare':
        res = PL.perturb_prepare(D, out, out.parent / 'work', tt, a.design, D.get('extra_model_features', ()))
    print(json.dumps(res, indent=1, default=str))
