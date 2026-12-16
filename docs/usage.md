# Usage & Workflows

GeneRhythm provides a single unified pipeline per task type via `scripts/run_task.py` and the modular `generhythm` Python API. Datasets enter only through adapters in `datasets/`; no pipeline step branches on dataset name.

## Command-Line Task Runner (`scripts/run_task.py`)

### 1. Differential Rhythm Analysis (DRG / DRP)

```bash
# Real time-series DRG (observed sampling times seen in >= 2 individuals)
python scripts/run_task.py drg allen_covid out/allen

# Pseudotime DRG (standard pseudotime trajectory, e.g. Monocle3, 10 equal-count bins)
python scripts/run_task.py drg t2d out/t2d

# Spatial directional DRG (10 evenly spaced waypoints x 100 nearest eligible spots)
python scripts/run_task.py drg spatial_libd out/spatial

# Paired scRNA-seq + scATAC-seq DRG / DRP + chromatin-primed genes
python scripts/run_task.py drg arsenic out/arsenic
```

Primary endpoints match the biological timescale prior of each dataset:
- `high_power`: acute real time-series (COVID-19 monocytes)
- `low_power`: chronic pseudotime progression (T2D adipose SVF)
- `full_power`: spatial laminar and paired multi-omic contrasts

### 2. Rhythmic Clustering & Comparator Benchmark

```bash
# Build model inputs (2,000 Keep-Ribo HVGs selected on all cells of the dataset file, min_cells=3)
python scripts/run_task.py inputs nasal out/nasal

# 1. Train unified LightGCN-VAE only (10 fixed seeds, 600 epochs, AdamW lr=5e-4, batch=512)
python scripts/run_task.py train out/nasal

# 2. Cluster genes in trained latent space & evaluate metrics (CH, DB, Co-expression Z)
python scripts/run_task.py cluster out/nasal

# Comparator inputs and runs (WGCNA, scNET, native scSTEM, JTK_CYCLE, MetaCycle, Oscope)
python scripts/run_task.py comparator_inputs nasal out/nasal
python scripts/run_task.py comparator rhythm out/nasal
python scripts/run_task.py comparator scstem out/nasal
python scripts/run_task.py comparator seed out/nasal --seed-index all --species human
python scripts/run_task.py comparator score out/nasal

# Simulated 20-dataset gene-pair module recovery curves (AUROC, AUPRC, AUMCC)
python scripts/run_task.py sim_curves out/sim_root out/sim_curves
```

### 3. Exact One-Hop *In Silico* Knockout Perturbation

```bash
# 1. CPU preparation (2 DRG curves + 100 rank-preserving cell-label shuffles)
python scripts/run_task.py perturb_prepare pdac out/pdac/group --design group

# 2. Train frozen LightGCN-VAE models (10 seeds, GPU)
python scripts/run_task.py train out/pdac/group

# 3. Run exact one-hop knockout perturbation + Westfall-Young maxT (FWER < 0.05)
python scripts/run_task.py perturb pdac out/pdac/group
```

### 4. Gene-Pair Concordance, Sonification, Enrichment & Survival

```bash
# Pairwise time- vs frequency-domain gene concordance (Figures S1-S2)
python scripts/run_task.py gene_pairs evidence.npz out/pairs --tag placenta --pair Amot,Wwc1
```

Python API examples:

```python
from generhythm import enrichment, sonification, survival
from datasets import pdac_bulk

# Functional & disease enrichment (requires internet)
gp_tbl = enrichment.gprofiler(query_genes, organism="hsapiens")
dis_tbl = enrichment.enrichr_disgenet(query_genes, description="PDAC_sig")

# Three-band wavelet sonification (smooth linear Tilt + Brightness modulation: 60-128 BPM, -6..+6 semitones, gate 0.54..0.18, max 4x)
scores = sonification.sonify_pair([case_curve, ctrl_curve], [t_case, t_ctrl], [per_case, per_ctrl])
sonification.write_musicxml(scores[0]["events"], scores[0]["frames"], "case_score.musicxml", tempo=scores[0]["tempo"])

# Multi-cohort PDAC LOCO-CV survival validation (requires optional extra 'survival')
d = pdac_bulk.load()
res = survival.benchmark(d["cohorts"], markers, d["order"], out_dir="out/survival")
```

## Method Summary & Key Parameters

- **Preprocessing (`generhythm.preprocessing`)**: `log1p(1e4 * count / total_counts)` before feature filtering; drop viral/antibody tags, `^MT-`, unannotated clone IDs, duplicate symbols, and features detected in `< 3` cells; keep nuclear ribosomal (`RPS*`/`RPL*`) and nuclear-encoded mitochondrial genes; Scanpy Seurat top 2,000 HVGs (or top 5,000 canonical-chromosome HVPs for scATAC-seq) selected on all cells/spots of each dataset file.
- **Model Inputs (`generhythm.model_inputs`)**:
  - Time block (`X_t`, 10-D): raw per-waypoint mean `log1p` values directly when $K = 10$; PCHIP onto uniform $[0, 1]$ 10-point grid (clipped $\ge 0$) when $K \neq 10$.
  - Frequency block (`X_f`, 200-D): forward-only `cmor2.0-1.0` CWT over 10 geometrically spaced periods in `[0.5, 1.0]` with boundary reliability (`minimum_coverage = 0.5`).
  - Cell block (`X_c`, 100-D): raw truncated-SVD projection onto a shared 100-D cell basis.
- **Model (`generhythm.model`)**: `RawInputLightGCNVAE_R11` with time–frequency–cell latent split, `sum_elbo_z10` loss, `beta_kl = 5e-3`, `frequency_only` decoder, and fixed co-expression weighted PPI operator $M_w = S_w$ ($\alpha = 1.0$, positive Pearson $r$ on 10-point PCHIP curves).
