"""Shared quantitative utilities for GeneRhythm gene-clustering benchmarks."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from importlib.metadata import version as package_version
from typing import Callable, Optional

import numpy as np
import pandas as pd
import anndata as ad
import scanpy as sc
from scipy.interpolate import PchipInterpolator
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, t
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from umap import UMAP

from Frequency_extract import calibrated_relative_wavelet_spectrum


TEMPORAL_MODULE_NAMES = (
    "increasing",
    "decreasing",
    "early_peak",
    "late_peak",
    "u_shaped",
    "inverted_u_shaped",
    "low_frequency_periodic",
    "higher_frequency_biphasic",
)


@dataclass(frozen=True)
class SyntheticTemporalConfig:
    """Configuration for a generic feature-by-observation simulation."""

    features_per_cluster: int = 125
    n_timepoints: int = 7
    n_replicates: int = 12
    baseline_mean: float = 3.0
    baseline_sd: float = 0.45
    amplitude_mean: float = 1.0
    amplitude_sd: float = 0.22
    replicate_effect_sd: float = 0.15
    additive_noise_sd: float = 0.24
    count_dispersion: float = 18.0
    missing_fraction: float = 0.08
    phase_sd: float = 0.035
    count_like_noise: bool = True
    random_seed: int = 0
    signal_to_noise: str = "medium"
    ordered_coordinates: Optional[tuple[float, ...]] = None


@dataclass
class SyntheticTemporalData:
    matrix: np.ndarray
    true_labels: np.ndarray
    feature_names: np.ndarray
    observation_metadata: pd.DataFrame
    module_names: tuple = TEMPORAL_MODULE_NAMES


def _canonical_temporal_patterns(time: np.ndarray) -> np.ndarray:
    time = np.asarray(time, float)
    early = np.exp(-0.5 * ((time - 0.25) / 0.13) ** 2)
    late = np.exp(-0.5 * ((time - 0.75) / 0.13) ** 2)
    patterns = np.vstack(
        [
            time,
            1.0 - time,
            early,
            late,
            4.0 * (time - 0.5) ** 2,
            1.0 - 4.0 * (time - 0.5) ** 2,
            0.5 + 0.5 * np.sin(2 * np.pi * time - np.pi / 2),
            0.5 + 0.5 * np.sin(4 * np.pi * time - np.pi / 2),
        ]
    )
    patterns -= patterns.min(axis=1, keepdims=True)
    patterns /= np.maximum(patterns.max(axis=1, keepdims=True), 1e-12)
    return patterns


def generate_synthetic_temporal_data(config: SyntheticTemporalConfig) -> SyntheticTemporalData:
    """Generate a generic numerical matrix and known feature-cluster labels.

    Rows are features. Columns are ordered observations, with replicate blocks
    described by the returned metadata. Missing observations are represented by
    ``NaN`` and are not silently imputed by the generator.
    """
    if config.signal_to_noise not in {"high", "medium", "low", "custom"}:
        raise ValueError("signal_to_noise must be high, medium, low, or custom")
    if config.n_timepoints < 5 or config.n_replicates < 1 or config.features_per_cluster < 2:
        raise ValueError("Simulation requires >=5 timepoints, >=1 replicate, and >=2 features/cluster")
    if not 0 <= config.missing_fraction < 1:
        raise ValueError("missing_fraction must be in [0, 1)")
    rng = np.random.default_rng(config.random_seed)
    multiplier = {"high": 1.55, "medium": 1.0, "low": 0.58, "custom": 1.0}[config.signal_to_noise]
    noise_multiplier = {"high": 0.55, "medium": 1.0, "low": 1.65, "custom": 1.0}[config.signal_to_noise]
    phase_multiplier = {"high": 0.45, "medium": 1.0, "low": 1.85, "custom": 1.0}[config.signal_to_noise]
    n_modules = len(TEMPORAL_MODULE_NAMES)
    n_features = n_modules * config.features_per_cluster
    labels = np.repeat(np.arange(n_modules), config.features_per_cluster)
    if config.ordered_coordinates is None:
        physical_time = np.linspace(0.0, 1.0, config.n_timepoints)
    else:
        physical_time = np.asarray(config.ordered_coordinates, dtype=float)
        if len(physical_time) != config.n_timepoints:
            raise ValueError("ordered_coordinates must match n_timepoints")
        if not np.all(np.isfinite(physical_time)) or np.any(np.diff(physical_time) <= 0):
            raise ValueError("ordered_coordinates must be finite and strictly increasing")
    span = float(physical_time[-1] - physical_time[0])
    if span <= 0:
        raise ValueError("ordered_coordinates must span a positive interval")
    time = (physical_time - physical_time[0]) / span
    canonical = _canonical_temporal_patterns(time)
    baseline = rng.normal(config.baseline_mean, config.baseline_sd, n_features)
    amplitude = np.maximum(
        0.05,
        rng.normal(config.amplitude_mean * multiplier, config.amplitude_sd, n_features),
    )
    feature_phase = rng.normal(0, config.phase_sd * phase_multiplier, n_features)
    matrix = np.empty((n_features, config.n_timepoints * config.n_replicates), dtype=float)
    metadata_rows = []
    column = 0
    for replicate in range(config.n_replicates):
        replicate_feature_effect = rng.normal(0, config.replicate_effect_sd, n_features)
        replicate_time_effect = rng.normal(0, config.replicate_effect_sd * 0.5, config.n_timepoints)
        for time_index, time_value in enumerate(time):
            pattern = np.empty(n_features, float)
            for feature_index, module in enumerate(labels):
                shifted = np.clip(time_value + feature_phase[feature_index], 0.0, 1.0)
                pattern[feature_index] = np.interp(shifted, time, canonical[module])
            latent = (
                baseline
                + amplitude * pattern
                + replicate_feature_effect
                + replicate_time_effect[time_index]
                + rng.normal(0, config.additive_noise_sd * noise_multiplier, n_features)
            )
            if config.count_like_noise:
                mean_count = np.exp(latent)
                dispersion = max(config.count_dispersion / noise_multiplier, 1e-3)
                rate = rng.gamma(dispersion, mean_count / dispersion)
                values = np.log1p(rng.poisson(rate)).astype(float)
            else:
                values = latent
            missing = rng.random(n_features) < config.missing_fraction
            values[missing] = np.nan
            matrix[:, column] = values
            metadata_rows.append(
                {
                    "observation": column,
                    "observation_group": f"replicate_{replicate + 1}",
                    "replicate_id": replicate,
                    "ordered_observation_index": time_index,
                    "ordered_coordinate": float(physical_time[time_index]),
                }
            )
            column += 1
    return SyntheticTemporalData(
        matrix=matrix,
        true_labels=labels,
        feature_names=np.asarray([f"feature_{index + 1:05d}" for index in range(n_features)]),
        observation_metadata=pd.DataFrame(metadata_rows),
    )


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


def build_temporal_feature_blocks(
    feature_by_observation: np.ndarray,
    ordered_index: np.ndarray,
    *,
    n_time_features: int = 100,
    n_frequency_features: int = 50,
    n_expression_features: int = 100,
    wavelet: str = "cmor2.0-1.0",
    frequency_enabled: bool = True,
    period_range_median_intervals: tuple[float, float] | None = None,
    grid_nyquist_guard: bool = False,
    frequency_representation: str = "spectrum",
    minimum_kernel_coverage: float = 0.5,
    frequency_content: str = "power",
) -> dict:
    """Build the existing 100+50+100 GeneRhythm input from a generic matrix."""
    if frequency_representation not in {"spectrum", "time_frequency"}:
        raise ValueError("frequency_representation must be spectrum or time_frequency")
    if frequency_content not in {"power", "complex", "modulus"}:
        raise ValueError("frequency_content must be power, complex or modulus")
    if frequency_content != "power" and frequency_representation != "time_frequency":
        raise ValueError("Complex coefficient content requires time_frequency")
    matrix = impute_featurewise_ordered(feature_by_observation, ordered_index)
    ordered_index = np.asarray(ordered_index, float)
    unique = np.sort(np.unique(ordered_index))
    if len(unique) < 5:
        raise ValueError("At least five ordered coordinates are required")
    mean_by_order = np.column_stack(
        [matrix[:, ordered_index == value].mean(axis=1) for value in unique]
    )
    grid = np.linspace(unique.min(), unique.max(), n_time_features)
    interpolated = PchipInterpolator(unique, mean_by_order.T, axis=0)(grid).T
    time_block = interpolated - interpolated.min(axis=1, keepdims=True)
    time_block /= np.maximum(time_block.max(axis=1, keepdims=True), 1e-12)
    if frequency_enabled:
        median_gap = float(np.median(np.diff(unique)))
        duration = float(unique.max() - unique.min())
        if period_range_median_intervals is None:
            min_period = 2.0 * median_gap
            max_period = max(duration / 2.0, min_period * 1.5)
        else:
            lower, upper = map(float, period_range_median_intervals)
            if lower < 2.0 or upper <= lower:
                raise ValueError(
                    "period_range_median_intervals must satisfy 2 <= lower < upper"
                )
            min_period = lower * median_gap
            # The shared normalized range is a union across schedules.  A
            # dataset-specific cap prevents extrapolating past its observed
            # duration while preserving the same lower Nyquist boundary.
            max_period = min(upper * median_gap, duration)
            if max_period <= min_period:
                max_period = min(duration, min_period * 1.5)
        if grid_nyquist_guard:
            min_period = max(min_period, 2.0 * float(grid[1] - grid[0]))
            if min_period >= max_period:
                raise ValueError("Interpolation grid leaves no physically supported frequency range")
        periods = np.geomspace(min_period, max_period, n_frequency_features)
        frequency_block, relative_power, diagnostics = calibrated_relative_wavelet_spectrum(
            interpolated,
            grid,
            periods,
            wavelet=wavelet,
            edge_fraction=0.25,
            scale_correction_exponent=1.0,
            temporal_summary="q75",
            power_temperature=1.0,
            return_time_frequency=frequency_representation == "time_frequency",
        )
    else:
        periods = np.full(n_frequency_features, np.nan)
        frequency_block = np.zeros((matrix.shape[0], n_frequency_features), dtype=float)
        relative_power = frequency_block.copy()
        diagnostics = {}
    standardized = (matrix - matrix.mean(axis=1, keepdims=True)) / np.maximum(
        matrix.std(axis=1, keepdims=True), 1e-12
    )
    components = min(n_expression_features, max(1, min(standardized.shape) - 1))
    expression = PCA(n_components=components, random_state=0).fit_transform(standardized)
    expression_block = np.zeros((matrix.shape[0], n_expression_features), dtype=float)
    expression_block[:, :components] = expression
    expression_block -= expression_block.min(axis=0, keepdims=True)
    expression_block /= np.maximum(expression_block.max(axis=0, keepdims=True), 1e-12)
    frequency_summary = frequency_block.copy()
    extra = {}
    if frequency_representation == "time_frequency":
        if not frequency_enabled:
            raise ValueError("Time-frequency matrices require enabled wavelet computation")
        from time_frequency_cnn import morlet_boundary_reliability
        weights, coverage = morlet_boundary_reliability(
            grid, periods, wavelet, minimum_coverage=minimum_kernel_coverage
        )
        frequency_grid = diagnostics.pop("time_frequency_model")
        corrected_power = diagnostics.pop("time_frequency_corrected_power")
        if frequency_content != "power":
            coefficients = diagnostics["time_frequency_complex_bounded"]
            real = coefficients.real if frequency_content == "complex" else np.abs(coefficients)
            imaginary = coefficients.imag if frequency_content == "complex" else np.zeros_like(real)
            frequency_grid = 0.5 + 0.5 * np.stack((real, imaginary), axis=1)
        frequency_block = frequency_grid.reshape(len(matrix), -1)
        extra = {"frequency_grid": frequency_grid.astype(np.float32),
                 "frequency_corrected_power": corrected_power.astype(np.float32),
                 "frequency_reliability": weights,
                 "frequency_kernel_coverage": coverage,
                 "frequency_grid_shape": [n_frequency_features, n_time_features],
                 "frequency_input_channels": 1 if frequency_content == "power" else 2,
                 "frequency_content": frequency_content,
                 "frequency_summary": frequency_summary.astype(np.float32)}
    full = np.concatenate([time_block, frequency_block, expression_block], axis=1).astype(np.float32)
    no_frequency = full.copy()
    no_frequency[:, n_time_features : n_time_features + frequency_block.shape[1]] = 0.0
    return {
        "full": full,
        "no_frequency": no_frequency,
        "time": time_block.astype(np.float32),
        "expression": expression_block.astype(np.float32),
        "frequency": np.asarray(frequency_block, np.float32),
        "frequency_representation": frequency_representation,
        **extra,
        "relative_power": np.asarray(relative_power, np.float32),
        "periods": periods,
        "dense_ordered_grid": grid,
        "spectral_diagnostics": diagnostics,
        "period_range_median_intervals_requested": (
            None if period_range_median_intervals is None
            else [float(period_range_median_intervals[0]), float(period_range_median_intervals[1])]
        ),
        "period_range_physical_realized": (
            None if not frequency_enabled else [float(periods[0]), float(periods[-1])]
        ),
    }


def dunn_index_from_distances(distances: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels)
    groups = np.unique(labels)
    min_inter, max_intra = np.inf, 0.0
    for i, group_a in enumerate(groups):
        ia = np.flatnonzero(labels == group_a)
        if len(ia) > 1:
            max_intra = max(max_intra, float(distances[np.ix_(ia, ia)].max()))
        for group_b in groups[i + 1 :]:
            ib = np.flatnonzero(labels == group_b)
            min_inter = min(min_inter, float(distances[np.ix_(ia, ib)].min()))
    return float(min_inter / max(max_intra, 1e-12))


def _minmax(values: pd.Series, higher_is_better: bool = True) -> np.ndarray:
    array = values.to_numpy(float)
    lo, hi = np.nanmin(array), np.nanmax(array)
    scaled = np.full_like(array, 0.5) if hi <= lo else (array - lo) / (hi - lo)
    return scaled if higher_is_better else 1.0 - scaled


def evaluate_latent_k_range(
    latent: np.ndarray,
    k_values=range(3, 10),
    random_state: int = 0,
    n_neighbors: int = 30,
    min_dist: float = 0.15,
    n_epochs: Optional[int] = None,
    kmeans_n_init: int = 50,
):
    """Return the unchanged four internal metrics on the standard 2-D UMAP."""
    embedding = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
        n_jobs=1,
        n_epochs=n_epochs,
    ).fit_transform(StandardScaler().fit_transform(latent))
    distances = pairwise_distances(embedding)
    rows, labels_by_k = [], {}
    for k in k_values:
        labels = KMeans(
            n_clusters=int(k), n_init=kmeans_n_init, random_state=random_state
        ).fit_predict(embedding)
        labels_by_k[int(k)] = labels
        rows.append(
            {
                "k": int(k),
                "calinski_harabasz": float(calinski_harabasz_score(embedding, labels)),
                "silhouette": float(silhouette_score(embedding, labels)),
                "davies_bouldin": float(davies_bouldin_score(embedding, labels)),
                "dunn": dunn_index_from_distances(distances, labels),
                "min_cluster_size": int(np.bincount(labels).min()),
                "max_cluster_size": int(np.bincount(labels).max()),
            }
        )
    metrics = pd.DataFrame(rows)
    metrics["norm_calinski_harabasz"] = _minmax(metrics["calinski_harabasz"])
    metrics["norm_silhouette"] = _minmax(metrics["silhouette"])
    metrics["norm_davies_bouldin"] = _minmax(metrics["davies_bouldin"], False)
    metrics["norm_dunn"] = _minmax(metrics["dunn"])
    metrics["integrated_geometric_score"] = metrics[
        ["norm_calinski_harabasz", "norm_silhouette", "norm_davies_bouldin", "norm_dunn"]
    ].mean(axis=1)
    selected = metrics.sort_values(
        ["integrated_geometric_score", "k"], ascending=[False, True]
    ).iloc[0]
    return metrics, embedding, labels_by_k, int(selected["k"])


def evaluate_internal_clustering(
    representation: np.ndarray,
    labels: np.ndarray,
    *,
    max_dunn_points: Optional[int] = None,
    random_state: int = 0,
) -> dict:
    """Evaluate one partition with the four historical internal indices.

    The function deliberately accepts an explicit representation.  Benchmark
    runners can therefore score every method in one *common* space instead of
    comparing method-native embeddings, which would confound the partition
    with the geometry learned by each method.  ``max_dunn_points`` is only a
    deterministic memory guard for very large feature universes.
    """
    values = np.asarray(representation, dtype=float)
    labels = np.asarray(labels)
    if values.ndim != 2 or values.shape[0] != len(labels):
        raise ValueError("representation rows must match labels")
    if not np.isfinite(values).all():
        raise ValueError("representation must contain only finite values")
    groups, counts = np.unique(labels, return_counts=True)
    if len(groups) < 2 or len(groups) >= len(labels):
        raise ValueError("internal indices require between 2 and n-1 clusters")

    dunn_values, dunn_labels = values, labels
    if max_dunn_points is not None and len(labels) > max_dunn_points:
        rng = np.random.default_rng(random_state)
        chosen = []
        # Stratification avoids dropping a small automatically discovered
        # community when applying the optional memory guard.
        for group in groups:
            members = np.flatnonzero(labels == group)
            quota = max(2, int(round(max_dunn_points * len(members) / len(labels))))
            chosen.extend(rng.choice(members, size=min(quota, len(members)), replace=False))
        chosen = np.asarray(sorted(set(chosen)), dtype=int)
        if len(chosen) > max_dunn_points:
            chosen = rng.choice(chosen, size=max_dunn_points, replace=False)
        dunn_values, dunn_labels = values[chosen], labels[chosen]
    distances = pairwise_distances(dunn_values)
    return {
        "n_features": int(len(labels)),
        "n_clusters": int(len(groups)),
        "min_cluster_size": int(counts.min()),
        "median_cluster_size": float(np.median(counts)),
        "max_cluster_size": int(counts.max()),
        "calinski_harabasz": float(calinski_harabasz_score(values, labels)),
        "silhouette": float(silhouette_score(values, labels)),
        "davies_bouldin": float(davies_bouldin_score(values, labels)),
        "dunn": dunn_index_from_distances(distances, dunn_labels),
        "dunn_n_features": int(len(dunn_labels)),
    }


def mask_frequency_latent(representation: np.ndarray, latent_dims=(6, 6, 6)) -> np.ndarray:
    """Zero the frequency block of a fitted representation without refitting.

    The other blocks and the caller's array are preserved exactly. Rebuilding
    the neighbour graph and clustering is the evaluator's responsibility.
    """
    values = np.asarray(representation)
    dims = tuple(int(d) for d in latent_dims)
    if len(dims) != 3 or any(d < 1 for d in dims):
        raise ValueError("latent_dims must contain three positive dimensions")
    if values.ndim != 2 or values.shape[1] != sum(dims):
        raise ValueError("representation shape does not match latent_dims")
    if not np.isfinite(values).all():
        raise ValueError("representation must contain finite values")
    masked = values.copy()
    masked[:, dims[0]:dims[0] + dims[1]] = 0
    return masked


def balance_latent_branches(latent, block_dims=(6, 5, 6), weights=(1., 1., 1.), *,
                           fit_rows=None, variance_floor=1e-12):
    """Center each branch and normalize its total variance before weighting.

    Calibration can be fitted on training rows only. Constant branches remain
    zero; individual low-variance coordinates are never separately inflated.
    """
    values = np.asarray(latent, dtype=float)
    dims = tuple(map(int, block_dims)); weights = np.asarray(weights, dtype=float)
    if values.ndim != 2 or values.shape[1] != sum(dims) or any(d <= 0 for d in dims):
        raise ValueError("Latent shape must match positive branch dimensions")
    if weights.shape != (len(dims),) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Branch weights must be finite and nonnegative")
    if not np.isfinite(values).all() or variance_floor <= 0:
        raise ValueError("Finite latent and positive variance floor required")
    training = values if fit_rows is None else values[np.asarray(fit_rows)]
    if len(training) < 2:
        raise ValueError("Calibration needs at least two training features")
    outputs, controls = [], []
    start = 0
    for size, weight in zip(dims, weights):
        stop = start + size
        center = training[:, start:stop].mean(0)
        variance = float(training[:, start:stop].var(0).sum())
        scale = np.sqrt(max(variance, variance_floor))
        output = (values[:, start:stop] - center) / scale * weight
        if variance <= variance_floor:
            output[:] = 0.
        outputs.append(output)
        controls.append({"start": start, "stop": stop, "center": center.tolist(),
                         "original_total_variance": variance, "scale": float(scale),
                         "weight": float(weight), "degenerate": variance <= variance_floor})
        start = stop
    return np.concatenate(outputs, axis=1).astype(np.float32), {
        "algorithm": "branch_total_variance", "fit_n_features": len(training),
        "variance_floor": variance_floor, "branches": controls}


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


def hungarian_macro_f1(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    """Macro F1 after one-to-one Hungarian matching of predicted to true modules."""
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)
    true_classes = np.unique(true_labels)
    predicted_classes = np.unique(predicted_labels)
    matrix = np.zeros((len(true_classes), len(predicted_classes)), dtype=int)
    for i, t in enumerate(true_classes):
        for j, p in enumerate(predicted_classes):
            matrix[i, j] = int(np.sum((true_labels == t) & (predicted_labels == p)))
    f1 = np.zeros_like(matrix, dtype=float)
    true_sizes = matrix.sum(axis=1)
    pred_sizes = matrix.sum(axis=0)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            denom = true_sizes[i] + pred_sizes[j]
            f1[i, j] = 0.0 if denom == 0 else 2.0 * matrix[i, j] / denom
    rows, cols = linear_sum_assignment(-f1)
    matched = np.zeros(len(true_classes), dtype=float)
    matched[rows] = f1[rows, cols]
    return float(matched.mean())


def external_cluster_metrics(true_labels: np.ndarray, predicted_labels: np.ndarray) -> dict:
    return {
        "ari": float(adjusted_rand_score(true_labels, predicted_labels)),
        "ami": float(adjusted_mutual_info_score(true_labels, predicted_labels)),
        "hungarian_macro_f1": hungarian_macro_f1(true_labels, predicted_labels),
    }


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


@dataclass
class GroupedHoldoutResult:
    fold_table: pd.DataFrame
    cluster_table: pd.DataFrame
    aggregate_table: pd.DataFrame


def grouped_holdout_coherence(
    feature_by_observation: np.ndarray,
    group_labels: np.ndarray,
    *,
    clusterer: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    fixed_assignments: Optional[np.ndarray] = None,
    permutations: int = 1000,
    max_pairs: Optional[int] = None,
    seed: int = 0,
) -> GroupedHoldoutResult:
    """Leave-one-group-out coherence with no observation leakage.

    ``clusterer`` receives only the training feature-by-observation matrix plus
    the integer indices of those training columns, and returns one cluster label
    per feature. Alternatively, fixed assignments may be supplied for methods
    that do not need refitting.
    """
    matrix = np.asarray(feature_by_observation, float)
    groups = np.asarray(group_labels)
    if matrix.ndim != 2 or matrix.shape[1] != len(groups):
        raise ValueError("group_labels must have one entry per observation column")
    if (clusterer is None) == (fixed_assignments is None):
        raise ValueError("Provide exactly one of clusterer or fixed_assignments")
    unique_groups = pd.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("At least two groups are required")
    fold_rows, cluster_rows = [], []
    for fold_index, held_group in enumerate(unique_groups):
        held = groups == held_group
        training = ~held
        if held.sum() < 3:
            continue
        labels = (
            np.asarray(clusterer(matrix[:, training], np.flatnonzero(training)))
            if clusterer is not None
            else np.asarray(fixed_assignments)
        )
        if len(labels) != matrix.shape[0]:
            raise ValueError("clusterer must return one label per feature")
        result = evaluate_feature_coherence(
            matrix[:, held],
            labels,
            permutations=permutations,
            max_pairs=max_pairs,
            seed=seed + fold_index,
        )
        fold_rows.append(
            {
                "held_out_group": held_group,
                "n_training_observations": int(training.sum()),
                "n_held_out_observations": int(held.sum()),
                "n_clusters": int(len(np.unique(labels))),
                **result.global_metrics,
            }
        )
        cluster = result.cluster_table.copy()
        cluster.insert(0, "held_out_group", held_group)
        cluster_rows.append(cluster)
    folds = pd.DataFrame(fold_rows)
    if folds.empty:
        raise ValueError("No group had at least three held-out observations")
    aggregate_rows = []
    for metric in [
        "within_median_spearman",
        "between_median_spearman",
        "delta_coherence",
        "median_coherence_z",
    ]:
        values = folds[metric].to_numpy(float)
        mean = float(values.mean())
        if len(values) > 1:
            half = float(
                t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
            )
        else:
            half = np.nan
        aggregate_rows.append(
            {
                "metric": metric,
                "n_held_out_groups": len(values),
                "mean": mean,
                "sd": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                "ci95_low": mean - half,
                "ci95_high": mean + half,
            }
        )
    return GroupedHoldoutResult(
        folds,
        pd.concat(cluster_rows, ignore_index=True),
        pd.DataFrame(aggregate_rows),
    )


@dataclass
class BootstrapCoherenceResult:
    replicate_table: pd.DataFrame
    cluster_replicate_table: pd.DataFrame
    summary_table: pd.DataFrame


def bootstrap_coherence_uncertainty(
    feature_by_observation: np.ndarray,
    cluster_assignments: np.ndarray,
    *,
    group_labels: Optional[np.ndarray] = None,
    n_bootstrap: int = 1000,
    permutations: int = 1000,
    confidence_level: float = 0.95,
    max_pairs: Optional[int] = None,
    seed: int = 0,
) -> BootstrapCoherenceResult:
    """Resampling CIs without claiming resamples are independent groups."""
    matrix = np.asarray(feature_by_observation, float)
    labels = np.asarray(cluster_assignments)
    if matrix.ndim != 2 or matrix.shape[0] != len(labels):
        raise ValueError("matrix rows must match cluster_assignments")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be in (0, 1)")
    rng = np.random.default_rng(seed)
    if group_labels is not None:
        groups = np.asarray(group_labels)
        if len(groups) != matrix.shape[1]:
            raise ValueError("group_labels must match observation columns")
        group_indices = [np.flatnonzero(groups == group) for group in pd.unique(groups)]
    else:
        group_indices = [np.arange(matrix.shape[1])]
    replicate_rows, cluster_rows = [], []
    for replicate in range(n_bootstrap):
        sampled = np.concatenate(
            [rng.choice(indices, size=len(indices), replace=True) for indices in group_indices]
        )
        result = evaluate_feature_coherence(
            matrix[:, sampled],
            labels,
            permutations=permutations,
            max_pairs=max_pairs,
            seed=seed + replicate + 1,
        )
        replicate_rows.append({"bootstrap": replicate, **result.global_metrics})
        cluster = result.cluster_table.copy()
        cluster.insert(0, "bootstrap", replicate)
        cluster_rows.append(cluster)
    replicate_table = pd.DataFrame(replicate_rows)
    cluster_table = pd.concat(cluster_rows, ignore_index=True)
    alpha = (1.0 - confidence_level) / 2.0
    summary_rows = []
    for metric in ["within_median_spearman", "delta_coherence", "median_coherence_z"]:
        values = replicate_table[metric]
        summary_rows.append(
            {
                "level": "overall",
                "cluster": np.nan,
                "metric": metric,
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "ci_low": float(values.quantile(alpha)),
                "ci_high": float(values.quantile(1 - alpha)),
                "confidence_level": confidence_level,
            }
        )
    for cluster_id, frame in cluster_table.groupby("cluster"):
        for metric in ["within_cluster_coherence", "coexpression_z"]:
            values = frame[metric]
            summary_rows.append(
                {
                    "level": "cluster",
                    "cluster": cluster_id,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "ci_low": float(values.quantile(alpha)),
                    "ci_high": float(values.quantile(1 - alpha)),
                    "confidence_level": confidence_level,
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary["resampling_note"] = (
        "bootstrap uncertainty conditional on the observed groups; resamples are not independent groups"
    )
    return BootstrapCoherenceResult(replicate_table, cluster_table, summary)
