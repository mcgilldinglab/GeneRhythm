# Public Datasets & `.h5ad` Preparation

`datasets/` provides two components:

1. **`datasets/prepare.py`** — Downloads public datasets (direct `.h5ad` files or raw count archives from GEO, ArrayExpress, spatialLIBD, cBioPortal, HIPPIE, and MIPPIE) and converts raw matrices into standardized AnnData (`.h5ad`) files under `GENERHYTHM_DATA` (default: `./data`).
2. **Dataset loaders (`datasets/<name>.py`)** — Thin adapters that read the standardized `.h5ad` files into the unified dictionary schema consumed by `generhythm.pipelines` and `scripts/run_task.py`.

## Usage

```bash
# List all public datasets, accessions, and target .h5ad paths
python -m datasets.prepare --list

# Download PPI reference networks (HIPPIE v2.3, HGNC, MIPPIE v1.0)
python -m datasets.prepare --dataset ppi --download

# Download and convert a specific dataset into standardized .h5ad
python -m datasets.prepare --dataset neural --download
python -m datasets.prepare --dataset spatial_libd --download
python -m datasets.prepare --dataset placenta --download
```

Set `GENERHYTHM_DATA=/path/to/data` if you store datasets outside `./data`.

## Dataset Catalog (Real Time-Series First, Then Pseudotime, Spatial & Multi-Omics)

| Adapter | Modality / Regime | Public Source / Accession | Target `.h5ad` / Files under `$GENERHYTHM_DATA` |
|---|---|---|---|
| `nasal` | scRNA-seq (real time-series) | COVID-19 Cell Atlas (direct `.h5ad`) | `covid19_nasal/challenge_nasal.h5ad` |
| `t1d` | scRNA-seq (real time-series) | ArrayExpress `E-MTAB-15832` (direct `.h5ad`) | `t1d_cd4/E-MTAB-15832.h5ad` |
| `allen_covid` | scRNA-seq (real time-series) | NCBI GEO `GSE173590` & `GSE190992` | `covid19_monocytes/covid19_monocytes.h5ad` (+ `pbmc_all.h5ad`) |
| `stephenson` | scRNA-seq (real time-series, ext. validation) | ArrayExpress `E-MTAB-10026` (direct `.h5ad`) | `covid19_stephenson/covid_portal_210320_with_raw.h5ad` |
| `placenta` | scRNA-seq (real time-series) | NCBI GEO `GSE156125` | `mouse_placenta/GSE156125_placenta.h5ad` |
| `neural` | scRNA-seq (pseudotime) | NCBI GEO `GSE119945` (MOCA Neural crest 2) | `mouse_neural/GSE119945_neural_crest.h5ad` |
| `t2d` | scRNA-seq (pseudotime) | NCBI GEO `GSE129363` | `t2d_adipose/GSE129363_t2d.h5ad` |
| `spatial_libd` | Spatial Visium (LIBD DLPFC 151673) | `spatialLIBD` (10x `.h5` + coordinates + layers) | `spatial_libd_151673/libd_151673.h5ad` |
| `arsenic` | Paired scRNA-seq + scATAC-seq | NCBI GEO `GSE240753` + Ensembl GRCm38 GTF | `arsenic_multiome/arsenic_rna.h5ad`, `arsenic_atac.h5ad` |
| `pdac` | scRNA-seq (pseudotime perturbation) | GSA `PRJCA001063` (direct `.h5ad`) | `pdac/PDAC_PRJCA001063.h5ad` |
| `pdac_bulk` | Bulk RNA-seq / microarray survival (8 cohorts) | TCGA-PAAD, `E-MTAB-6134`, `GSE183795`, CPTAC-3, `GSE71729`, ICGC-QCMG, `GSE57495`, `GSE79668` | `pdac_bulk/<cohort>.h5ad` |
| `ppi` | Protein–protein interaction priors | HIPPIE v2.3, HGNC, MIPPIE v1.0 | `ppi/hippie_v2_3.txt`, `hgnc_complete_set.txt`, `mippie_*.tsv` |
