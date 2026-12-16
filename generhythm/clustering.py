"""Gene clustering on the Zsc latent and its evaluation (08_run_fig3_461_unit.py): default Scanpy Leiden; CH and DB on the gene-wise
z-scored observed curve points; co-expression Z (1000 permutations, 50,000 pairs); frequency-masked ablation."""
import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

from .core.benchmark import leiden_default_clustering, evaluate_feature_coherence
from .core.model import canonical
from .model import LAT, zsc


def evaluate(matrix, native_one_profile):
    """matrix: genes x observed curve points; native_one_profile: genes x 11. Returns metrics of the full and frequency-masked latent."""
    xe = np.asarray(matrix, float)
    ze = (xe - xe.mean(axis=1, keepdims=True)) / np.maximum(xe.std(axis=1, keepdims=True), 1e-12)
    z = zsc(native_one_profile)
    res = {}
    for tag, zz in (('full', z), ('masked', np.concatenate([z[:, :LAT[0]], np.zeros_like(z[:, LAT[0]:LAT[0] + LAT[1]]), z[:, LAT[0] + LAT[1]:]], 1))):
        lab = np.asarray(leiden_default_clustering(zz)[0]).astype(int)
        res[tag] = dict(labels=lab, k=len(set(lab)), CH_z=float(calinski_harabasz_score(ze, lab)),
                        DB_z=float(davies_bouldin_score(ze, lab)),
                        coexpression_z=float(evaluate_feature_coherence(xe, canonical(lab.astype(str)), permutations=1000, max_pairs=50000,
                                                                        seed=0).global_metrics['median_coherence_z']))
    return res
