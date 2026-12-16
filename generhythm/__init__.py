"""GeneRhythm: gene rhythm analysis of single-cell, spatial and multi-omic data.

Layout (see README):
  generhythm.core          core time-frequency, wavelet, graph, and LightGCN-VAE implementations
  generhythm.preprocessing normalisation + the feature filter (Keep-Ribo QC, detected in >= 3 analysed cells, HVG / HVP)
  generhythm.points        curve points: pseudotime (Monocle3 + pieces), real time (sampling times), spatial windows, random halves
  generhythm.drg           the unified differential-rhythm engine + Wilcoxon DE + frequency-only features
  generhythm.model_inputs  model input blocks (time / frequency / raw cell projection) and graph curves
  generhythm.model         PPI graph, training, Zsc latent
  generhythm.clustering    default Leiden on the Zsc latent + Fig. 3 metrics
  generhythm.sim_curves    Fig. 3D / Fig. S3B / Fig. S4 gene-pair module recovery curves (AUROC, AUPRC, AUMCC)
  generhythm.gene_pairs    Figs. S1-S2 pairwise time- vs frequency-domain gene concordance
  generhythm.perturbation  exact one-hop knockout + maxT
  generhythm.enrichment    g:Profiler, Enrichr DisGeNET, peak annotation, link50, primed genes
  generhythm.sonification  three-band wavelet sonification + MusicXML (the Fig. 2 / Fig. 4 / Fig. 5 scores)
  generhythm.survival      external bulk-cohort survival validation of a gene panel (Fig. 6 panel f)
  generhythm.plotting      matplotlib visualization helpers for clustering, DRG/DRP, enrichment, perturbation & survival
  generhythm.pipelines     one pipeline per task type; datasets enter only through generhythm/datasets adapters
"""
__version__ = "2.6.1"
