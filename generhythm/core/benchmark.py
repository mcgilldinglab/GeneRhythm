"""Default Scanpy Leiden on gene embeddings and the co-expression coherence metric.

Core reference implementation for GeneRhythm."""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from importlib.metadata import version as package_version
from typing import Optional
import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy.stats import rankdata


def impute_featurewise_ordered(matrix: np.ndarray, ordered_index: np.ndarray) -> np.ndarray:
    """Interpolate missing values within each feature on an ordered coordinate."""
    values = np.asarray(matrix, float).copy()
    ordered_index = np.asarray(ordered_index, float)
    if values.ndim != 2 or values.shape[1] != len(ordered_index):
        raise ValueError("matrix must be feature-by-observation and match ordered_index")
    for row in range(values.shape[0]):
        valid = np.isfinite(values[row])
        if valid.sum() == 0:
            raise ValueError(f"Feature row {row} contains no finite observations")
        if valid.sum() == 1:
            values[row, ~valid] = values[row, valid][0]
        elif not valid.all():
            # Duplicate ordered coordinates arise from replicates. Aggregate the
            # available values at each coordinate before interpolation.
            frame = pd.DataFrame({"x": ordered_index[valid], "y": values[row, valid]})
            grouped = frame.groupby("x", sort=True)["y"].mean()
            values[row, ~valid] = np.interp(
                ordered_index[~valid], grouped.index.to_numpy(float), grouped.to_numpy(float)
            )
    return values


def leiden_default_clustering(representation: np.ndarray) -> tuple[np.ndarray, dict]:
    """Cluster feature embeddings with Scanpy's default Leiden workflow.

    No cluster count or Leiden resolution is supplied.  This mirrors the
    manuscript method: Scanpy builds its default neighbour graph and Leiden's
    default resolution determines the number of communities automatically.
    The Scanpy defaults include deterministic ``random_state=0`` in the
    current supported release.
    """
    values = np.asarray(representation, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 3:
        raise ValueError("representation must be a 2-D array with at least three rows")
    if not np.isfinite(values).all():
        raise ValueError("representation must contain only finite values")
    adata = ad.AnnData(X=values)
    sc.pp.neighbors(adata)
    sc.tl.leiden(adata)
    categories = adata.obs["leiden"].astype("category")
    labels = categories.cat.codes.to_numpy(dtype=int)
    counts = np.bincount(labels)
    diagnostics = {
        "algorithm": "scanpy_default_leiden",
        "scanpy_version": package_version("scanpy"),
        "leiden_backend": "scanpy release default (leidenalg for the recorded version)",
        "leiden_resolution": 1.0,
        "random_state": 0,
        "n_clusters": int(len(counts)),
        "cluster_sizes": counts.astype(int).tolist(),
        "n_neighbors": 15,
        "cluster_count_was_predefined": False,
    }
    return labels, diagnostics


def spearman_feature_correlation(observation_by_feature: np.ndarray) -> np.ndarray:
    """Spearman feature-feature correlations across ordered observations."""
    values = np.asarray(observation_by_feature, float)
    ranks = np.apply_along_axis(rankdata, 0, values)
    ranks -= ranks.mean(axis=0, keepdims=True)
    denom = np.sqrt(np.sum(ranks * ranks, axis=0))
    variable = denom > 1e-12
    ranks[:, variable] /= denom[variable]
    ranks[:, ~variable] = 0.0
    correlation = ranks.T @ ranks
    correlation[~variable, :] = np.nan
    correlation[:, ~variable] = np.nan
    diagonal = np.flatnonzero(variable)
    correlation[diagonal, diagonal] = 1.0
    return np.clip(correlation, -1.0, 1.0)


def sampled_upper_triangle(
    matrix: np.ndarray,
    indices_a: np.ndarray,
    indices_b: np.ndarray | None,
    rng: np.random.Generator,
    max_pairs: Optional[int],
) -> np.ndarray:
    indices_a = np.asarray(indices_a, int)
    if indices_b is None:
        row, col = np.triu_indices(len(indices_a), k=1)
        values = matrix[indices_a[row], indices_a[col]]
    else:
        indices_b = np.asarray(indices_b, int)
        values = matrix[np.ix_(indices_a, indices_b)].ravel()
    if max_pairs is not None and len(values) > max_pairs:
        values = values[rng.choice(len(values), size=max_pairs, replace=False)]
    return values[np.isfinite(values)]


@dataclass
class CoexpressionResult:
    cluster_table: pd.DataFrame
    global_metrics: dict


def _finite_median(values) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan


def coexpression_enrichment(
    observation_by_feature: np.ndarray,
    labels: np.ndarray,
    permutations: int = 1000,
    max_pairs: Optional[int] = None,
    seed: int = 0,
) -> CoexpressionResult:
    """Exact-size null enrichment and within-vs-between separation."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    correlation = spearman_feature_correlation(observation_by_feature)
    all_indices = np.arange(correlation.shape[0])
    rows, within_values = [], []
    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)
        observed_pairs = sampled_upper_triangle(correlation, members, None, rng, max_pairs)
        observed = float(np.median(observed_pairs)) if len(observed_pairs) else np.nan
        null = np.empty(permutations, dtype=float)
        for permutation in range(permutations):
            random_members = rng.choice(all_indices, size=len(members), replace=False)
            pairs = sampled_upper_triangle(correlation, random_members, None, rng, max_pairs)
            null[permutation] = np.median(pairs) if len(pairs) else np.nan
        finite_null = null[np.isfinite(null)]
        null_mean = float(finite_null.mean()) if len(finite_null) else np.nan
        sd = float(finite_null.std(ddof=1)) if len(finite_null) > 1 else np.nan
        z_score = (
            float((observed - null_mean) / sd)
            if np.isfinite(observed) and np.isfinite(sd) and sd > 1e-12
            else np.nan
        )
        empirical_p = (
            float((1 + np.sum(finite_null >= observed)) / (len(finite_null) + 1))
            if np.isfinite(observed) and len(finite_null)
            else np.nan
        )
        rows.append(
            {
                "cluster": cluster.item() if isinstance(cluster, np.generic) else cluster,
                "n_features": int(len(members)),
                "n_finite_within_pairs": int(len(observed_pairs)),
                "observed_median_spearman": observed,
                "random_mean_median_spearman": null_mean,
                "random_sd_median_spearman": sd,
                "coexpression_z": z_score,
                "empirical_p_upper": empirical_p,
                "n_finite_random_sets": int(len(finite_null)),
            }
        )
        within_values.append(observed_pairs)
    nonempty_within = [x for x in within_values if len(x)]
    within = np.concatenate(nonempty_within) if nonempty_within else np.asarray([], dtype=float)
    between_values = []
    groups = np.unique(labels)
    per_pair_budget = (
        None
        if max_pairs is None
        else max(100, max_pairs // max(1, len(groups) * (len(groups) - 1) // 2))
    )
    for a, b in itertools.combinations(groups, 2):
        between_values.append(
            sampled_upper_triangle(
                correlation, np.flatnonzero(labels == a), np.flatnonzero(labels == b),
                rng, per_pair_budget,
            )
        )
    between = np.concatenate(between_values) if between_values else np.asarray([], dtype=float)
    within_median = float(np.median(within)) if len(within) else np.nan
    between_median = float(np.median(between)) if len(between) else np.nan
    cluster_table = pd.DataFrame(rows).rename(
        columns={
            "observed_median_spearman": "within_cluster_coherence",
            "random_mean_median_spearman": "random_coherence_mean",
            "random_sd_median_spearman": "random_coherence_sd",
        }
    )
    variable_features = np.isfinite(np.diag(correlation))
    global_metrics = {
            "within_median_spearman": within_median,
            "between_median_spearman": between_median,
            "delta_coexpression": within_median - between_median,
            "delta_coherence": within_median - between_median,
            "ratio_coexpression": float(within_median / between_median) if abs(between_median) > 1e-12 else np.nan,
            "median_cluster_coherence": _finite_median(
                cluster_table["within_cluster_coherence"]
            ),
            "median_coherence_z": _finite_median(cluster_table["coexpression_z"]),
            "n_observations": int(observation_by_feature.shape[0]),
            "n_features": int(observation_by_feature.shape[1]),
            "n_variable_features": int(variable_features.sum()),
        }
    return CoexpressionResult(cluster_table, global_metrics)


def evaluate_feature_coherence(
    feature_by_observation: np.ndarray,
    cluster_assignments: np.ndarray,
    *,
    permutations: int = 1000,
    max_pairs: Optional[int] = None,
    seed: int = 0,
) -> CoexpressionResult:
    """Generic feature-by-observation interface for coherence validation."""
    matrix = np.asarray(feature_by_observation, float)
    labels = np.asarray(cluster_assignments)
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        raise ValueError("matrix rows must match cluster_assignments")
    if matrix.shape[1] < 3:
        raise ValueError("At least three observations are required for correlation")
    if not np.isfinite(matrix).all():
        matrix = impute_featurewise_ordered(matrix, np.arange(matrix.shape[1]))
    return coexpression_enrichment(
        matrix.T,
        labels,
        permutations=permutations,
        max_pairs=max_pairs,
        seed=seed,
    )
