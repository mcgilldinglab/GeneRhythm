# GeneRhythm

[![Documentation Status](https://readthedocs.org/projects/generhythm/badge/?version=latest)](https://generhythm.readthedocs.io/en/latest/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Dual](https://img.shields.io/badge/License-PolyForm%20Noncommercial%20%7C%20Commercial-blue.svg)](LICENSE)

## Overview

<p align="center">
  <img src="docs/_static/main.png" alt="GeneRhythm Overview" width="820"/>
</p>

Dynamic gene-expression programs govern development, tissue remodeling, and disease progression, yet most single-cell analyses operate exclusively in the time domain—capturing changes in mean abundance or trajectory shape while overlooking how transcriptional activity is rhythmically organized across scales. **GeneRhythm** is a unified computational framework that reformulates single-cell, spatial, and multi-omic gene dynamics in the time–frequency domain using complex Morlet wavelet decomposition and a graph-regularized variational autoencoder (**LightGCN-VAE**). Working seamlessly along **real experimental sampling times** as well as **inferred pseudotime**, GeneRhythm groups genes by shared rhythmic structure, uncovers disease-associated differential rhythms missed by conventional differential expression, detects chromatin-primed regulatory loci in paired scATAC-seq/scRNA-seq data, prioritizes therapeutic targets and drugs via rhythmic *in silico* knockout perturbation, and translates multi-scale gene rhythms into structured, playable musical scores.

For detailed instructions, API documentation, and interactive examples, please visit:

* **Documentation**: [https://generhythm.readthedocs.io/](https://generhythm.readthedocs.io/)
* **Interactive Gene Sonification Portal**: [http://dinglab.rimuhc.ca/generhythm/](http://dinglab.rimuhc.ca/generhythm/)

## Key Capabilities

1. **Time–Frequency Decomposition**: Extracts multi-scale rhythmic representations from gene expression along real time-series trajectories (via optimal-transport paths) or inferred pseudotime using complex Morlet continuous wavelet transforms with boundary-reliability weighting.
2. **Rhythmic Gene Clustering**: Embeds genes into a joint time–frequency–cell latent space via a unified LightGCN-VAE to identify functionally coherent regulatory modules even when genes exhibit divergent time-domain trajectories.
3. **Differential Rhythm Analysis**: Detects condition-specific differentially rhythmic genes (DRGs) through rank-preserving cell-label permutation testing, recovering disease markers missed by conventional mean-expression testing.
4. **Spatial Transcriptomics Analysis**: Extends frequency-domain modeling along anatomically ordered spatial axes to resolve directional laminar regulatory programs across tissue architecture.
5. **Multi-Omics Chromatin Priming**: Integrates paired scATAC-seq and scRNA-seq trajectories to uncover differentially rhythmic chromatin peaks (DRPs) and chromatin-primed genes whose regulatory rhythms shift prior to detectable transcriptional divergence.
6. **Rhythmic *In Silico* Perturbation**: Evaluates single-gene, drug-target, and pathway knockouts in the learned latent space with family-wise error control (Westfall–Young `maxT`) to prioritize candidate regulators, therapeutics, and survival-linked disease signatures.
7. **Rhythmic Signal Sonification**: Converts three-band wavelet features into duration-conserving MusicXML 4.0 scores, enabling intuitive global visual and auditory comparison across disease states and dynamic regimes.

## Installation

### Prerequisites

* Python >= 3.9 (with PyTorch and Scanpy)
* R >= 4.1 with `monocle3` (optional, required only when inferring pseudotime trajectories from single-snapshot data)

### Install from Source

```bash
git clone https://github.com/mcgilldinglab/GeneRhythm.git
cd GeneRhythm
pip install -e .
```

Optional dependencies for real-time optimal-transport trajectories (`moscot`), survival validation (`lifelines`), and documentation building:

```bash
pip install -e ".[realtime,survival,docs]"
```

## Quick Start

GeneRhythm provides a unified command-line entry point (`scripts/run_task.py`) as well as a modular Python API (`generhythm`).

```bash
# 1. Differential rhythm analysis (real time-series, pseudotime, spatial, or multi-omics)
python scripts/run_task.py drg allen_covid out/covid_drg
python scripts/run_task.py drg spatial_libd out/spatial_drg
python scripts/run_task.py drg arsenic out/arsenic_multiome

# 2. Rhythmic gene clustering (prepare inputs -> train model -> cluster genes)
python scripts/run_task.py inputs nasal out/nasal_clustering
python scripts/run_task.py train out/nasal_clustering
python scripts/run_task.py cluster out/nasal_clustering

# 3. Rhythmic in silico knockout perturbation (prepare -> train model -> perturb)
python scripts/run_task.py perturb_prepare pdac out/pdac_perturb --design group
python scripts/run_task.py train out/pdac_perturb
python scripts/run_task.py perturb pdac out/pdac_perturb
```

See the [Usage Guide](docs/usage.md) and [API Reference](docs/api_reference.md) for full workflow options, custom dataset adapters, sonification, functional enrichment, and survival benchmarking.

## Tutorials

Reproducible per-dataset Jupyter notebooks with embedded outputs covering all main analyses are available in [`docs/tutorials/`](docs/tutorials/):

* [Real-time COVID-19 nasal challenge: rhythmic clustering and high-frequency modules (Figures 2 & 3)](docs/tutorials/01_realtime_covid19_nasal_clustering.ipynb)
* [Pseudotime mouse embryonic neural crest: rhythmic clustering and low-frequency modules (Figures 2 & 3)](docs/tutorials/02_pseudotime_mouse_embryo_neural_clustering.ipynb)
* [Real-time T1D CD4⁺ T cells, 20-dataset simulation benchmark, and pairwise gene concordance (Figure 3 & Figures S1–S4)](docs/tutorials/03_realtime_t1d_and_simulation_benchmark.ipynb)
* [Real-time COVID-19 PBMC CD14⁺ monocytes: differential rhythm (`S100A8`) and external replication (Figure 4 & Figures S8–S9)](docs/tutorials/05_realtime_covid19_monocyte_drg_and_validation.ipynb)
* [Pseudotime human T2D adipose SVF: differential rhythm (`S100A12`) and clustering (Figures 3, 4 & S8)](docs/tutorials/04_pseudotime_t2d_adipose_drg_and_clustering.ipynb)
* [Spatial transcriptomics (LIBD human DLPFC): directional laminar rhythms (`RORB`) (Figure 5)](docs/tutorials/06_spatial_libd_dlpfc_drg.ipynb)
* [Paired scRNA-seq + scATAC-seq (arsenic-exposed plaque immune cells): chromatin-primed genes (`Hsd11b1`) (Figure 5 & Figure S10)](docs/tutorials/07_multiome_arsenic_plaque_scatac_primed.ipynb)
* [Rhythmic *in silico* perturbation (COVID-19 & PDAC), drug/pathway screening, and eight-cohort PDAC survival validation (Figure 6 & Figures S11–S12)](docs/tutorials/08_perturbation_covid19_pdac_and_survival.ipynb)

## Contact

For questions, bug reports, or collaboration inquiries, please open an issue on GitHub or contact **Jun Ding** ([jun.ding@mcgill.ca](mailto:jun.ding@mcgill.ca)).

## Licensing

GeneRhythm is offered under two licensing options:

- **Noncommercial:** [PolyForm Noncommercial License 1.0.0](LICENSE-NONCOMMERCIAL.txt), under its complete, unmodified terms.
- **Commercial:** uses outside those permissions require a separate written agreement with the copyright holders or their authorized representatives. Contact [jun.ding@mcgill.ca](mailto:jun.ding@mcgill.ca).

See [LICENSE](LICENSE) and [commercial licensing](COMMERCIAL-LICENSING.md) for scope and details. Earlier licenses and third-party notices remain applicable to the material they cover. This is a source-available licensing model with a noncommercial restriction; it is not an OSI open-source license.
