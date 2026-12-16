# Reproducible Per-Dataset Tutorials

All eight main-figure analyses (Figures 2–6 and Figures S1–S12) are packaged as self-contained Jupyter notebooks calling the `generhythm` v2.6.1 Python API directly:

| Notebook | Main Figures | Dataset & Modality |
|---|---|---|
| `01_realtime_covid19_nasal_clustering.ipynb` | Figures 2A–2E, 2K & 3 | Human COVID-19 nasal challenge (real time-series) |
| `02_pseudotime_mouse_embryo_neural_clustering.ipynb` | Figures 2F–2J, 2L & 3 | Mouse embryonic neural crest (MOCA GSE119945, pseudotime) |
| `03_realtime_t1d_and_simulation_benchmark.ipynb` | Figure 3 & Figures S1–S4 | Human T1D CD4+ T cells (E-MTAB-15832, real time-series), 20 simulated datasets (10 real-time + 10 pseudotime; AUROC/AUPRC/AUMCC), & pairwise gene concordance |
| `04_pseudotime_t2d_adipose_drg_and_clustering.ipynb` | Figures 3, 4F–4J & S8 | Human T2D adipose SVF (GSE129363, pseudotime DRG & clustering) |
| `05_realtime_covid19_monocyte_drg_and_validation.ipynb` | Figures 4A–4E, S8 & S9 | Human COVID-19 PBMC CD14+ monocytes (GSE173590/GSE190992, real-time DRG) & Stephenson external replication |
| `06_spatial_libd_dlpfc_drg.ipynb` | Figures 5A–5F | LIBD human DLPFC 10x Visium section 151673 (spatial DRG) |
| `07_multiome_arsenic_plaque_scatac_primed.ipynb` | Figures 5G–5L & S10 | Mouse arsenic atherosclerotic plaque (GSE240753, paired scRNA + scATAC chromatin priming) |
| `08_perturbation_covid19_pdac_and_survival.ipynb` | Figure 6 & Figures S6, S11–S12 | COVID-19 & PDAC rhythmic *in silico* knockout perturbation + 8-cohort PDAC survival |

```{toctree}
:maxdepth: 1

tutorials/01_realtime_covid19_nasal_clustering
tutorials/02_pseudotime_mouse_embryo_neural_clustering
tutorials/03_realtime_t1d_and_simulation_benchmark
tutorials/04_pseudotime_t2d_adipose_drg_and_clustering
tutorials/05_realtime_covid19_monocyte_drg_and_validation
tutorials/06_spatial_libd_dlpfc_drg
tutorials/07_multiome_arsenic_plaque_scatac_primed
tutorials/08_perturbation_covid19_pdac_and_survival
```
