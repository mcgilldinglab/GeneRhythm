# GeneRhythm Documentation

**GeneRhythm** is a unified, modular computational framework for analyzing temporal, spatial, and multi-omic gene expression dynamics through a joint **Time–Frequency–Cell** latent representation.

![GeneRhythm Framework Overview](_static/main.png)

## Highlights of GeneRhythm (v2.6.1)

- **Single Unified LightGCN-VAE**: One fixed architecture (`RawInputLightGCNVAE_R11`) powers both **rhythmic gene clustering (Figures 2–3)** and **in silico knockout perturbation (Figure 6)**.
- **Multi-Modality Trajectory Support**: Unified preprocessing for **real time-series** (`moscot` optimal-transport Viterbi paths), **pseudotime** (Monocle3 root-to-leaf 10-bin profiles), **spatial transcriptomics** (directional 10-waypoint `WIN=100` profiles), and **multi-omic scRNA + scATAC**.
- **Complex Morlet Wavelet & Boundary Reliability**: Forward-only `cmor2.0-1.0` CWT across normalized periods `[0.5, 1.0]` (or `[0.5, 1.0]` of the shorter trajectory span in physical time) with deterministic boundary-coverage weights (`minimum_coverage = 0.5`).
- **Context-Specific Positive-Correlation PPI LightGCN**: Fixed symmetric operator $M_w = S_w = D_w^{-1/2}(W + I)D_w^{-1/2}$ with $W_{ij} = \max(0, r_{ij})$, enabling **exact 1-hop algebraic knockout** (oracle error $< 10^{-5}$).
- **Differential Rhythm Analysis (Figures 4–5)**: Rank-preserving permutation-calibrated detection of differentially rhythmic genes (DRGs), accessibility peaks (DRPs), and chromatin-primed genes without arbitrary expression thresholds.
- **Benchmarking, Pairwise Concordance & Survival Validation**: Full comparator suite (`generhythm.comparators`), gene-pair module recovery curves (`generhythm.sim_curves`: AUROC, AUPRC, AUMCC), time- vs frequency-domain gene-pair concordance (`generhythm.gene_pairs`), functional enrichment (`generhythm.enrichment`: g:Profiler and Enrichr DisGeNET), and multi-cohort LOCO-CV survival validation (`generhythm.survival`).
- **Three-Band Wavelet Sonification**: High / Mid / Low frequency-band engraving into clean MusicXML 4.0 scores (`generhythm.sonification`).
- **Modular CLI & Dataset Adapters**: Reproducible task pipelines via `scripts/run_task.py` and dataset adapters in `datasets/`.

```{toctree}
:maxdepth: 2
:caption: User Guide

installation
usage
tutorials
api_reference
```

## Licensing

GeneRhythm is offered under two licensing options:

- **Noncommercial:** PolyForm Noncommercial License 1.0.0 (`LICENSE-NONCOMMERCIAL.txt`), under its complete, unmodified terms.
- **Commercial:** uses outside those permissions require a separate written agreement with the copyright holders or their authorized representatives. Contact [jun.ding@mcgill.ca](mailto:jun.ding@mcgill.ca).

See `LICENSE` and `COMMERCIAL-LICENSING.md` in the repository root for scope and details. Earlier licenses and third-party notices remain applicable to the material they cover. This is a source-available licensing model with a noncommercial restriction; it is not an OSI open-source license.
