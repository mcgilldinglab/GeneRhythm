# -*- coding: utf-8 -*-

import json
import os
import re

import anndata
import numpy as np
import pandas as pd
import pywt
import scanpy as sc
from scipy.interpolate import make_interp_spline
from sklearn.metrics import pairwise_distances


TRAJECTORY_META_ROWS = ("time", "path", "sep", "step", "id")
TIME_KEY_CANDIDATES = (
    "latent_time",
    "velocity_pseudotime",
    "pseudotime",
    "pseudo_time",
    "dpt_pseudotime",
    "palantir_pseudotime",
    "veloagent_pseudotime",
    "agent_time",
    "time",
)
OBSERVED_TIME_KEY_CANDIDATES = (
    "sampling_time_hours",
    "sampling_time",
    "timepoint",
    "time_point",
    "author_day",
    "developmental_time",
    "development_stage_original",
)
INFERRED_TIME_KEY_TOKENS = (
    "pseudotime",
    "pseudo_time",
    "latent_time",
    "velocity_time",
    "agent_time",
)
PATH_KEY_CANDIDATES = (
    "path",
    "path_id",
    "trajectory",
    "trajectory_id",
    "lineage",
    "lineage_id",
    "branch",
    "branch_id",
    "traj",
    "traj_id",
    "cell_path",
)
CELL_KEY_CANDIDATES = ("cellID", "cell_id", "cell", "barcode", "obs_names")
GENE_KEY_CANDIDATES = ("gene_name", "gene_id", "gene", "var_names")
VALUE_KEY_CANDIDATES = (
    "splice",
    "spliced",
    "Ms",
    "expression",
    "expr",
    "count",
    "counts",
    "value",
)


def _as_path(path):
    return os.fspath(path) if isinstance(path, os.PathLike) else path


def _is_anndata(obj):
    return isinstance(obj, anndata.AnnData)


def _to_dense_array(matrix):
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix)


def _get_adata_matrix(adata, layer=None):
    if layer is None:
        return adata.X
    if layer not in adata.layers:
        raise KeyError("AnnData does not contain layer '%s'." % layer)
    return adata.layers[layer]


def _pick_existing_key(container, preferred, candidates, key_name):
    if preferred is not None:
        if isinstance(preferred, str):
            if preferred in container:
                return preferred
            raise KeyError("%s '%s' was not found." % (key_name, preferred))
        return preferred

    for key in candidates:
        if key in container:
            return key
    return None


def _resolve_vector(frame_or_obs, key, expected_len, key_name, required=True):
    if key is None:
        if required:
            raise ValueError("Could not infer %s; please pass the key explicitly." % key_name)
        return None

    if isinstance(key, str):
        if key not in frame_or_obs:
            if required:
                raise KeyError("%s '%s' was not found." % (key_name, key))
            return None
        values = frame_or_obs[key].to_numpy()
    else:
        values = np.asarray(key)

    if len(values) != expected_len:
        raise ValueError(
            "%s has length %d, but %d values were expected."
            % (key_name, len(values), expected_len)
        )
    return values


def _load_trajectory_frame(trajectory):
    trajectory = _as_path(trajectory)
    if isinstance(trajectory, pd.DataFrame):
        return trajectory.copy()
    if isinstance(trajectory, str):
        return pd.read_csv(trajectory, index_col=0)
    raise TypeError("trajectory must be an AnnData, a pandas DataFrame, or a CSV path.")


def _complete_formatted_trajectory(trajectory_info):
    trajectory_info = trajectory_info.copy()
    missing_required = [row for row in ("time", "path") if row not in trajectory_info.index]
    if missing_required:
        raise ValueError(
            "Formatted trajectory must contain index rows: %s."
            % ", ".join(missing_required)
        )

    n_cols = trajectory_info.shape[1]
    if "sep" not in trajectory_info.index:
        trajectory_info.loc["sep"] = np.ones(n_cols, dtype=int)
    if "step" not in trajectory_info.index:
        trajectory_info.loc["step"] = np.arange(1, n_cols + 1, dtype=int)
    if "id" not in trajectory_info.index:
        trajectory_info.loc["id"] = np.arange(1, n_cols + 1, dtype=int)

    gene_rows = [row for row in trajectory_info.index if row not in TRAJECTORY_META_ROWS]
    return trajectory_info.loc[gene_rows + list(TRAJECTORY_META_ROWS)]


def _save_formatted_trajectory(trajectory_info, dataset=None, output_csv=None, save_csv=False):
    if output_csv is None and save_csv and dataset is not None:
        output_csv = "%s_trajectory.csv" % dataset
    if output_csv is not None:
        trajectory_info.to_csv(output_csv)


def _encode_paths(path_values, n_cells):
    if path_values is None:
        return np.ones(n_cells, dtype=int), {1: 1}

    path_series = pd.Series(path_values)
    numeric = pd.to_numeric(path_series, errors="coerce")
    if numeric.notna().all():
        encoded = numeric.to_numpy()
        if np.all(np.isclose(encoded, np.round(encoded))):
            encoded = np.round(encoded).astype(int)
        return encoded, dict((v, v) for v in pd.unique(encoded))

    categories = pd.Categorical(path_series)
    mapping = dict((cat, i + 1) for i, cat in enumerate(categories.categories))
    encoded = categories.codes.astype(float) + 1
    encoded[categories.codes < 0] = np.nan
    return encoded, mapping


def _mean_expression(matrix, row_indices, agg):
    block = matrix[row_indices, :]
    if agg == "mean":
        values = block.mean(axis=0)
        return np.asarray(values).reshape(-1)
    if agg == "median":
        return np.median(_to_dense_array(block), axis=0)
    raise ValueError("agg must be either 'mean' or 'median'.")


def _is_inferred_time_key(key):
    """Return True when a column name denotes an inferred rather than observed time."""
    if not isinstance(key, str):
        return False
    normalized = key.strip().lower().replace("-", "_")
    return any(token in normalized for token in INFERRED_TIME_KEY_TOKENS)


def parse_mouse_prenatal_time(value, birth_embryonic_day=19.0, output_unit="hours"):
    """Parse the Qiu et al. mouse prenatal atlas sampling labels.

    Examples include ``E1125`` (E11.25), ``E1433.3`` (E14.333), and
    ``P0020`` (20 minutes after birth).  Returned values represent physical
    sampling time, never expression-derived pseudotime.

    Parameters
    ----------
    value
        Numeric time or an atlas label.
    birth_embryonic_day
        Embryonic-day coordinate assigned to ``P0000``.  The GSE228590
        standard bins place birth at E19/P0.
    output_unit
        ``"hours"`` (default) or ``"days"``, both measured from E0.
    """
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        result_days = float(value)
    else:
        label = str(value).strip().upper().replace(" ", "")
        embryonic_range = re.fullmatch(
            r"(E\d{3,}(?:\.\d+)?)-(E\d{3,}(?:\.\d+)?)", label
        )
        conventional_e = re.fullmatch(r"E(\d+(?:\.\d+)?)", label)
        encoded_e = re.fullmatch(r"E(\d{3,}(?:\.\d+)?)", label)
        postpartum = re.fullmatch(r"P(\d{2})(\d{2})(?:\.(\d+))?", label)

        if embryonic_range:
            start = parse_mouse_prenatal_time(
                embryonic_range.group(1),
                birth_embryonic_day=birth_embryonic_day,
                output_unit="days",
            )
            stop = parse_mouse_prenatal_time(
                embryonic_range.group(2),
                birth_embryonic_day=birth_embryonic_day,
                output_unit="days",
            )
            result_days = (start + stop) / 2.0
        elif encoded_e and "." not in label[1:]:
            result_days = float(encoded_e.group(1)) / 100.0
        elif encoded_e and float(encoded_e.group(1)) >= 100:
            result_days = float(encoded_e.group(1)) / 100.0
        elif conventional_e:
            result_days = float(conventional_e.group(1))
        elif postpartum:
            hours = int(postpartum.group(1))
            minutes_text = postpartum.group(2)
            if postpartum.group(3):
                minutes_text += "." + postpartum.group(3)
            minutes = float(minutes_text)
            if minutes >= 60:
                raise ValueError("Invalid postpartum minute field in '%s'." % value)
            result_days = float(birth_embryonic_day) + (hours + minutes / 60.0) / 24.0
        else:
            raise ValueError(
                "Unsupported mouse prenatal time label '%s'. Expected E1125, "
                "E0800-E0850, E11.25, or P0020 style labels." % value
            )

    if output_unit == "days":
        return result_days
    if output_unit == "hours":
        return result_days * 24.0
    raise ValueError("output_unit must be either 'hours' or 'days'.")


def _coerce_observed_times(values, time_parser=None):
    labels = pd.Series(values)
    if time_parser in ("mouse_prenatal", "gse228590"):
        parser = parse_mouse_prenatal_time
    elif callable(time_parser):
        parser = time_parser
    elif time_parser is None:
        numeric = pd.to_numeric(labels, errors="coerce")
        if numeric.notna().sum() != labels.notna().sum():
            raise ValueError(
                "Observed sampling times are not numeric. Pass time_parser='mouse_prenatal' "
                "for GSE228590 author_day labels or provide a callable parser."
            )
        return numeric.to_numpy(dtype=float), labels.astype(str).to_numpy()
    else:
        raise ValueError("time_parser must be None, 'mouse_prenatal', 'gse228590', or callable.")

    parsed = []
    for value in labels:
        parsed.append(np.nan if pd.isna(value) else parser(value))
    return np.asarray(parsed, dtype=float), labels.astype(str).to_numpy()


def _aggregate_expression_rows(matrix, row_indices, agg):
    return _mean_expression(matrix, np.asarray(row_indices, dtype=int), agg)


def _build_observed_time_trajectory(
    expression,
    gene_names,
    time_values,
    time_labels,
    path_values=None,
    replicate_values=None,
    min_cells_per_time=1,
    min_replicates_per_time=1,
    cell_agg="mean",
    replicate_agg="mean",
):
    """Aggregate cells at exact observed times, optionally balancing embryos/replicates."""
    if min_cells_per_time < 1 or min_replicates_per_time < 1:
        raise ValueError("Minimum cell and replicate counts must be at least 1.")
    if expression.shape[0] != len(time_values):
        raise ValueError(
            "Expression has %d cells, but %d observed sampling times were provided."
            % (expression.shape[0], len(time_values))
        )

    encoded_paths, path_mapping = _encode_paths(path_values, expression.shape[0])
    replicate_values = None if replicate_values is None else np.asarray(replicate_values)
    valid = np.isfinite(time_values) & pd.notna(encoded_paths)
    if replicate_values is not None:
        valid &= pd.notna(replicate_values)
    if not np.any(valid):
        raise ValueError("No cells with valid observed time/path/replicate values were found.")

    reverse_path_mapping = dict((encoded, original) for original, encoded in path_mapping.items())
    columns = []
    points = []
    summary_rows = []
    point_id = 1

    for path_id in sorted(pd.unique(encoded_paths[valid])):
        path_mask = valid & (encoded_paths == path_id)
        step = 1
        for observed_time in sorted(pd.unique(time_values[path_mask])):
            cell_idx = np.where(path_mask & (time_values == observed_time))[0]
            if len(cell_idx) < min_cells_per_time:
                continue

            if replicate_values is None:
                expression_value = _aggregate_expression_rows(expression, cell_idx, cell_agg)
                n_replicates = np.nan
            else:
                replicate_profiles = []
                for replicate in pd.unique(replicate_values[cell_idx]):
                    replicate_idx = cell_idx[replicate_values[cell_idx] == replicate]
                    replicate_profiles.append(
                        _aggregate_expression_rows(expression, replicate_idx, cell_agg)
                    )
                if len(replicate_profiles) < min_replicates_per_time:
                    continue
                replicate_profiles = np.vstack(replicate_profiles)
                if replicate_agg == "mean":
                    expression_value = replicate_profiles.mean(axis=0)
                elif replicate_agg == "median":
                    expression_value = np.median(replicate_profiles, axis=0)
                else:
                    raise ValueError("replicate_agg must be either 'mean' or 'median'.")
                n_replicates = len(replicate_profiles)

            labels_here = sorted(pd.unique(time_labels[cell_idx]).astype(str))
            column = "T%d" % point_id
            points.append(
                np.concatenate(
                    [
                        expression_value,
                        np.asarray([observed_time, path_id, 1, step, point_id]),
                    ]
                )
            )
            columns.append(column)
            summary_rows.append(
                {
                    "column": column,
                    "time": float(observed_time),
                    "time_label": "|".join(labels_here),
                    "path": path_id,
                    "path_label": str(reverse_path_mapping.get(path_id, path_id)),
                    "n_cells": int(len(cell_idx)),
                    "n_replicates": n_replicates,
                    "time_source": "observed",
                }
            )
            point_id += 1
            step += 1

    if not points:
        raise ValueError("No observed-time groups passed the requested minimum counts.")

    index = list(map(str, gene_names)) + list(TRAJECTORY_META_ROWS)
    trajectory_info = pd.DataFrame(np.column_stack(points), index=index, columns=columns)
    trajectory_info = _complete_formatted_trajectory(trajectory_info)
    summary = pd.DataFrame(summary_rows)
    for path_id, group in summary.groupby("path"):
        if group["time"].nunique() < 2:
            raise ValueError("Path %s has fewer than two unique observed times." % path_id)

    trajectory_info.attrs.update(
        {
            "time_source": "observed",
            "pseudotime_used": False,
            "replicate_balanced": replicate_values is not None,
        }
    )
    return trajectory_info, summary


def _build_formatted_trajectory(
    expression,
    gene_names,
    time_values,
    path_values=None,
    n_bins=20,
    min_cells_per_bin=1,
    agg="mean",
):
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    if min_cells_per_bin < 1:
        raise ValueError("min_cells_per_bin must be at least 1.")

    time_values = pd.to_numeric(pd.Series(time_values), errors="coerce").to_numpy()
    if expression.shape[0] != len(time_values):
        raise ValueError(
            "Expression has %d cells, but %d pseudotime values were provided."
            % (expression.shape[0], len(time_values))
        )

    encoded_paths, _ = _encode_paths(path_values, expression.shape[0])
    valid = np.isfinite(time_values) & pd.notna(encoded_paths)
    if not np.any(valid):
        raise ValueError("No cells with valid pseudotime/path values were found.")

    columns = []
    trajectory_blocks = []
    point_id = 1

    for path_id in sorted(pd.unique(encoded_paths[valid])):
        cell_idx = np.where(valid & (encoded_paths == path_id))[0]
        if len(cell_idx) == 0:
            continue
        cell_idx = cell_idx[np.argsort(time_values[cell_idx])]
        chunks = np.array_split(cell_idx, min(n_bins, len(cell_idx)))
        step = 1

        for chunk in chunks:
            if len(chunk) < min_cells_per_bin:
                continue
            expr_mean = _mean_expression(expression, chunk, agg)
            point = np.concatenate(
                [
                    expr_mean,
                    np.asarray(
                        [
                            float(np.nanmean(time_values[chunk])),
                            path_id,
                            1,
                            step,
                            point_id,
                        ],
                        dtype=float,
                    ),
                ]
            )
            trajectory_blocks.append(point)
            columns.append("T%d" % point_id)
            point_id += 1
            step += 1

    if not trajectory_blocks:
        raise ValueError("No trajectory bins were generated.")

    index = list(map(str, gene_names)) + list(TRAJECTORY_META_ROWS)
    trajectory_info = pd.DataFrame(
        np.column_stack(trajectory_blocks), index=index, columns=columns
    )
    return _complete_formatted_trajectory(trajectory_info)


def _choose_value_key(df, value_key):
    if value_key is not None:
        if value_key not in df.columns:
            raise KeyError("value_key '%s' was not found." % value_key)
        return value_key
    for key in VALUE_KEY_CANDIDATES:
        if key in df.columns:
            return key
    raise ValueError("Could not infer expression value column; pass value_key explicitly.")


def _choose_column(df, preferred, candidates, key_name):
    if preferred is not None:
        if preferred not in df.columns:
            raise KeyError("%s '%s' was not found." % (key_name, preferred))
        return preferred
    for key in candidates:
        if key in df.columns:
            return key
    raise ValueError("Could not infer %s; pass it explicitly." % key_name)


def _cell_metadata_from_frame(df, cell_key):
    if cell_key is None:
        for candidate in CELL_KEY_CANDIDATES:
            if candidate in df.columns:
                cell_key = candidate
                break

    if cell_key is not None:
        if cell_key not in df.columns:
            raise KeyError("cell_key '%s' was not found." % cell_key)
        meta = df.drop_duplicates(cell_key).set_index(cell_key)
        meta.index = meta.index.astype(str)
        return meta

    if df.index.is_unique:
        meta = df.copy()
        meta.index = meta.index.astype(str)
        return meta

    raise ValueError("Could not infer cell_key; pass it explicitly.")


def _frame_with_adata_to_trajectory(
    df,
    adata,
    time_key,
    path_key,
    expression_layer,
    cell_key,
    n_bins,
    min_cells_per_bin,
    agg,
):
    meta = _cell_metadata_from_frame(df, cell_key)
    time_key = _pick_existing_key(meta, time_key, TIME_KEY_CANDIDATES, "time_key")
    if time_key is None:
        raise ValueError("Could not infer pseudotime column; pass time_key explicitly.")

    path_key = _pick_existing_key(meta, path_key, PATH_KEY_CANDIDATES, "path_key")
    cells = adata.obs_names.astype(str)
    missing = [cell for cell in cells if cell not in meta.index]
    if missing:
        raise ValueError(
            "%d AnnData cells were not found in the trajectory table, e.g. %s."
            % (len(missing), ", ".join(missing[:5]))
        )

    aligned = meta.loc[cells]
    time_values = aligned[time_key].to_numpy()
    path_values = aligned[path_key].to_numpy() if path_key is not None else None

    return _build_formatted_trajectory(
        _get_adata_matrix(adata, expression_layer),
        adata.var_names,
        time_values,
        path_values=path_values,
        n_bins=n_bins,
        min_cells_per_bin=min_cells_per_bin,
        agg=agg,
    )


def _long_frame_to_trajectory(
    df,
    time_key,
    path_key,
    cell_key,
    gene_key,
    value_key,
    n_bins,
    min_cells_per_bin,
    agg,
):
    cell_key = _choose_column(df, cell_key, CELL_KEY_CANDIDATES, "cell_key")
    gene_key = _choose_column(df, gene_key, GENE_KEY_CANDIDATES, "gene_key")
    value_key = _choose_value_key(df, value_key)

    time_key = _pick_existing_key(df, time_key, TIME_KEY_CANDIDATES, "time_key")
    if time_key is None:
        raise ValueError("Could not infer pseudotime column; pass time_key explicitly.")
    path_key = _pick_existing_key(df, path_key, PATH_KEY_CANDIDATES, "path_key")

    expression_df = df.pivot_table(
        index=cell_key, columns=gene_key, values=value_key, aggfunc=agg, fill_value=0
    )
    expression_df.index = expression_df.index.astype(str)
    expression_df.columns = expression_df.columns.astype(str)

    meta_agg = {time_key: "mean"}
    if path_key is not None:
        meta_agg[path_key] = lambda x: x.dropna().iloc[0] if len(x.dropna()) else np.nan
    cell_meta = df.groupby(cell_key).agg(meta_agg)
    cell_meta.index = cell_meta.index.astype(str)
    cell_meta = cell_meta.loc[expression_df.index]

    return _build_formatted_trajectory(
        expression_df.to_numpy(),
        expression_df.columns,
        cell_meta[time_key].to_numpy(),
        path_values=cell_meta[path_key].to_numpy() if path_key is not None else None,
        n_bins=n_bins,
        min_cells_per_bin=min_cells_per_bin,
        agg=agg,
    )


def _adata_from_long_frame(df, cell_key=None, gene_key=None, value_key=None, agg="mean"):
    cell_key = _choose_column(df, cell_key, CELL_KEY_CANDIDATES, "cell_key")
    gene_key = _choose_column(df, gene_key, GENE_KEY_CANDIDATES, "gene_key")
    value_key = _choose_value_key(df, value_key)
    expression_df = df.pivot_table(
        index=cell_key, columns=gene_key, values=value_key, aggfunc=agg, fill_value=0
    )
    adata = anndata.AnnData(expression_df.to_numpy())
    adata.obs_names = expression_df.index.astype(str)
    adata.var_names = expression_df.columns.astype(str)
    return adata


def frequency_extract_format(
    trajectory,
    adata=None,
    dataset=None,
    time_key=None,
    path_key=None,
    expression_layer=None,
    cell_key=None,
    gene_key=None,
    value_key=None,
    n_bins=20,
    min_cells_per_bin=1,
    agg="mean",
    save_csv=False,
    output_csv=None,
):
    """
    Format an inferred/imported trajectory for scGeneRhythm frequency extraction.

    The returned DataFrame uses the repository's trajectory format:
    gene rows followed by metadata rows ``time``, ``path``, ``sep``, ``step``
    and ``id``. The input can be an already formatted CSV/DataFrame, AnnData
    with pseudotime in ``obs``, cell metadata plus AnnData expression, or a
    long expression table such as cellDancer output.
    """
    if _is_anndata(trajectory):
        time_key = _pick_existing_key(
            trajectory.obs, time_key, TIME_KEY_CANDIDATES, "time_key"
        )
        if time_key is None:
            raise ValueError("Could not infer pseudotime key from AnnData.obs.")
        path_key = _pick_existing_key(
            trajectory.obs, path_key, PATH_KEY_CANDIDATES, "path_key"
        )
        time_values = _resolve_vector(trajectory.obs, time_key, trajectory.n_obs, "time_key")
        path_values = (
            _resolve_vector(trajectory.obs, path_key, trajectory.n_obs, "path_key", False)
            if path_key is not None
            else None
        )
        trajectory_info = _build_formatted_trajectory(
            _get_adata_matrix(trajectory, expression_layer),
            trajectory.var_names,
            time_values,
            path_values=path_values,
            n_bins=n_bins,
            min_cells_per_bin=min_cells_per_bin,
            agg=agg,
        )
    else:
        df = _load_trajectory_frame(trajectory)
        if "time" in df.index and "path" in df.index:
            trajectory_info = _complete_formatted_trajectory(df)
        elif adata is not None:
            trajectory_info = _frame_with_adata_to_trajectory(
                df,
                adata,
                time_key,
                path_key,
                expression_layer,
                cell_key,
                n_bins,
                min_cells_per_bin,
                agg,
            )
        else:
            trajectory_info = _long_frame_to_trajectory(
                df,
                time_key,
                path_key,
                cell_key,
                gene_key,
                value_key,
                n_bins,
                min_cells_per_bin,
                agg,
            )

    _save_formatted_trajectory(trajectory_info, dataset, output_csv, save_csv)
    return trajectory_info


def format_observed_time(
    adata,
    time_key=None,
    path_key=None,
    replicate_key=None,
    expression_layer=None,
    time_parser=None,
    time_origin="first",
    min_cells_per_time=1,
    min_replicates_per_time=1,
    cell_agg="mean",
    replicate_agg="mean",
    dataset=None,
    save_csv=False,
    output_csv=None,
    output_summary_csv=None,
    return_summary=False,
):
    """Format single-cell data using exact experimental sampling times.

    Unlike :func:`frequency_extract_format`, this entry point is strict: it
    only searches observed-time column names and rejects pseudotime/latent-time
    keys. Cells are grouped by their exact sampling time instead of being split
    into equal-sized pseudotime bins. If ``replicate_key`` is provided, cells
    are averaged within each biological replicate first, and replicate means
    are then aggregated so large embryos do not dominate a time point.
    """
    if not _is_anndata(adata):
        raise TypeError("adata must be an AnnData object for observed-time formatting.")

    time_key = _pick_existing_key(
        adata.obs, time_key, OBSERVED_TIME_KEY_CANDIDATES, "observed time_key"
    )
    if time_key is None:
        raise ValueError(
            "Could not infer an observed sampling-time column. Pass time_key explicitly; "
            "pseudotime columns are intentionally not considered."
        )
    if _is_inferred_time_key(time_key):
        raise ValueError(
            "time_key '%s' is inferred pseudotime/latent time. "
            "format_observed_time requires an experimental sampling-time column." % time_key
        )

    raw_time_values = _resolve_vector(adata.obs, time_key, adata.n_obs, "observed time_key")
    time_values, time_labels = _coerce_observed_times(raw_time_values, time_parser=time_parser)
    finite_time = np.isfinite(time_values)
    if not np.any(finite_time):
        raise ValueError("The observed sampling-time column contains no valid times.")
    if time_origin == "first":
        time_values = time_values - np.nanmin(time_values)
    elif time_origin not in (None, "absolute"):
        if isinstance(time_origin, (int, float, np.integer, np.floating)):
            time_values = time_values - float(time_origin)
        else:
            raise ValueError("time_origin must be 'first', 'absolute', None, or numeric.")

    path_key = _pick_existing_key(adata.obs, path_key, PATH_KEY_CANDIDATES, "path_key")
    path_values = (
        _resolve_vector(adata.obs, path_key, adata.n_obs, "path_key", False)
        if path_key is not None
        else None
    )

    if replicate_key is None:
        replicate_values = None
    else:
        replicate_values = _resolve_vector(
            adata.obs, replicate_key, adata.n_obs, "replicate_key"
        )

    trajectory_info, summary = _build_observed_time_trajectory(
        _get_adata_matrix(adata, expression_layer),
        adata.var_names,
        time_values,
        time_labels,
        path_values=path_values,
        replicate_values=replicate_values,
        min_cells_per_time=min_cells_per_time,
        min_replicates_per_time=min_replicates_per_time,
        cell_agg=cell_agg,
        replicate_agg=replicate_agg,
    )
    trajectory_info.attrs.update(
        {
            "time_key": time_key,
            "time_parser": getattr(time_parser, "__name__", time_parser),
            "time_origin": time_origin,
            "replicate_key": replicate_key,
            "path_key": path_key,
        }
    )

    _save_formatted_trajectory(trajectory_info, dataset, output_csv, save_csv)
    if output_summary_csv is not None:
        summary.to_csv(output_summary_csv, index=False)
    if return_summary:
        return trajectory_info, summary
    return trajectory_info


def _prepare_path_data(trajectory_info, path_id):
    trajectory_info = _complete_formatted_trajectory(trajectory_info)
    gene_rows = [row for row in trajectory_info.index if row not in TRAJECTORY_META_ROWS]

    raw_paths = trajectory_info.loc["path"]
    paths = pd.to_numeric(raw_paths, errors="coerce")
    if path_id is None:
        mask = np.ones(trajectory_info.shape[1], dtype=bool)
    elif paths.notna().any():
        mask = np.asarray(paths == path_id)
    else:
        mask = np.asarray(raw_paths.astype(str) == str(path_id))
    if not np.any(mask):
        raise ValueError("No trajectory points found for path_id=%s." % path_id)

    y = trajectory_info.loc[gene_rows, :].iloc[:, mask]
    y = y.apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    x = pd.to_numeric(trajectory_info.loc["time"].iloc[mask], errors="coerce").to_numpy()

    valid = np.isfinite(x)
    x = x[valid]
    y = y[:, valid]
    if len(x) < 2:
        raise ValueError("At least two trajectory points are required.")

    order = np.argsort(x)
    x = x[order]
    y = y[:, order]

    unique_x = []
    unique_y = []
    for value in pd.unique(x):
        same = x == value
        unique_x.append(value)
        unique_y.append(y[:, same].mean(axis=1))
    x = np.asarray(unique_x, dtype=float)
    y = np.column_stack(unique_y)
    if len(x) < 2:
        raise ValueError("At least two unique pseudotime values are required.")
    return x, y, gene_rows


def _frequency_features_from_trajectory(
    trajectory_info,
    path_id=1,
    n_smooth=100,
    smooth_k=3,
    wavelet="mexh",
    scales=None,
    threshold=0.01,
):
    if scales is None:
        scales = np.arange(1, 51)

    x, y, gene_rows = _prepare_path_data(trajectory_info, path_id)
    k = min(int(smooth_k), len(x) - 1)
    x_smooth = np.linspace(start=x.min(), stop=x.max(), num=n_smooth)
    y_smooth = make_interp_spline(x, y.transpose(), k=k)(x_smooth)

    dt = x_smooth[1] - x_smooth[0] if len(x_smooth) > 1 else 1.0
    coeffs, _ = pywt.cwt(y_smooth.transpose(), scales, wavelet, sampling_period=dt)
    coeffs_thresh = pywt.threshold(coeffs, threshold, mode="soft")

    yf_smooth = np.sum(coeffs_thresh, axis=2).T
    yf_info = np.abs(yf_smooth)
    yf_den = yf_info.max(axis=1)
    yf_den[yf_den == 0] = 1.0
    yf_info = yf_info / yf_den[:, None]

    y_info = y_smooth.transpose()
    y_den = y_info.max(axis=1)
    y_den[y_den == 0] = 1.0
    y_info = y_info / y_den[:, None]
    return np.concatenate((y_info, yf_info), axis=1), gene_rows


def calibrated_relative_wavelet_spectrum(
    signals,
    sample_times,
    periods,
    wavelet="mexh",
    edge_fraction=0.5,
    scale_correction_exponent=1.0,
    temporal_summary="mean",
    power_temperature=1.0,
    quantile_limits=(0.01, 0.99),
    return_time_frequency=False,
):
    """Return scale-corrected relative wavelet spectra and model features.

    Parameters
    ----------
    signals : array-like, shape (n_genes, n_dense_time)
        Uniformly sampled, interpolated time-domain profiles.
    sample_times : array-like, shape (n_dense_time,)
        Physical time coordinate for ``signals``.
    periods : array-like, shape (n_scales,)
        Physically calibrated equivalent periods in the same unit as time.

    Notes
    -----
    The historical implementation averaged absolute CWT coefficients and then
    divided every gene by its maximum.  Because CWT coefficient magnitude is
    scale-dependent, that representation tends to rise monotonically toward
    long periods.  Here we remove each gene's linear trend, standardize its
    residual variance, divide wavelet power by a configurable scale exponent,
    exclude scale-specific edge regions, and close each spectrum to relative
    power. The temporal summary may be a mean or an upper quantile when brief
    local changes are the target. The returned
    model block is robustly scaled across genes at each period to [0, 1], which
    is compatible with the sigmoid GeneRhythm decoder without forcing genes
    into pre-labelled high- or low-frequency classes.

    Returns
    -------
    model_features : ndarray, shape (n_genes, n_scales)
        Across-gene robust scaling of log relative power, bounded to [0, 1].
    relative_power : ndarray, shape (n_genes, n_scales)
        Per-gene spectra summing to one (uniform for zero-residual genes).
    diagnostics : dict of ndarrays
        Equivalent spectral period, frequency centroid, residual variance and
        zero-residual flags for downstream auditing.
    """
    signals = np.asarray(signals, dtype=float)
    sample_times = np.asarray(sample_times, dtype=float)
    periods = np.asarray(periods, dtype=float)
    if signals.ndim != 2 or signals.shape[1] != len(sample_times):
        raise ValueError("signals must be genes x time and match sample_times")
    if len(sample_times) < 4 or not np.all(np.diff(sample_times) > 0):
        raise ValueError("sample_times must be strictly increasing with at least four values")
    spacing = np.diff(sample_times)
    if not np.allclose(spacing, np.median(spacing), rtol=1e-5, atol=1e-8):
        raise ValueError("sample_times must be uniformly spaced for calibrated CWT")
    if periods.ndim != 1 or np.any(periods <= 0) or not np.all(np.diff(periods) > 0):
        raise ValueError("periods must be a strictly increasing positive vector")
    if scale_correction_exponent < 0:
        raise ValueError("scale_correction_exponent must be non-negative")
    if temporal_summary not in {"mean", "q75", "q90"}:
        raise ValueError("temporal_summary must be mean, q75, or q90")
    if power_temperature <= 0:
        raise ValueError("power_temperature must be positive")

    # Vectorized least-squares removal of a gene-specific intercept and slope.
    centered_time = sample_times - sample_times.mean()
    design = np.column_stack([np.ones(len(sample_times)), centered_time])
    coefficients = np.linalg.lstsq(design, signals.T, rcond=None)[0]
    residual = signals - (design @ coefficients).T
    residual_sd = residual.std(axis=1, ddof=1)
    zero_residual = residual_sd <= 1e-10
    standardized = residual / np.maximum(residual_sd[:, None], 1e-10)

    dt = float(np.median(spacing))
    central_frequency = float(pywt.central_frequency(wavelet))
    scales = periods * central_frequency / dt
    cwt, _ = pywt.cwt(standardized, scales, wavelet, sampling_period=dt, axis=-1)
    corrected_power = np.square(np.abs(cwt)) / np.power(
        scales[:, None, None], float(scale_correction_exponent)
    )

    duration = float(sample_times[-1] - sample_times[0])
    distance_to_edge = np.minimum(sample_times - sample_times[0], sample_times[-1] - sample_times)
    spectrum = np.empty((signals.shape[0], len(periods)), dtype=float)
    valid_counts = []
    for index, period in enumerate(periods):
        edge = min(float(edge_fraction) * period, 0.45 * duration)
        valid = distance_to_edge >= edge
        if valid.sum() < 3:
            valid = distance_to_edge >= np.quantile(distance_to_edge, 0.5)
        local_power = corrected_power[index][:, valid]
        if temporal_summary == "mean":
            spectrum[:, index] = local_power.mean(axis=1)
        else:
            quantile = 0.75 if temporal_summary == "q75" else 0.90
            spectrum[:, index] = np.quantile(local_power, quantile, axis=1)
        valid_counts.append(int(valid.sum()))

    spectrum = np.power(np.maximum(spectrum, 0), float(power_temperature))
    total = spectrum.sum(axis=1, keepdims=True)
    relative = spectrum / np.maximum(total, 1e-15)
    relative[zero_residual] = 1.0 / len(periods)
    log_relative = np.log(relative + 1e-12)
    lower_q, upper_q = quantile_limits
    lower = np.quantile(log_relative, lower_q, axis=0, keepdims=True)
    upper = np.quantile(log_relative, upper_q, axis=0, keepdims=True)
    model = (log_relative - lower) / np.maximum(upper - lower, 1e-12)
    model = np.clip(model, 0.0, 1.0)

    frequencies = 1.0 / periods
    centroid_frequency = (relative * frequencies[None, :]).sum(axis=1)
    equivalent_period = 1.0 / np.maximum(centroid_frequency, 1e-15)
    diagnostics = {
        "periods": periods,
        "scales": scales,
        "wavelet": str(wavelet),
        "edge_fraction": float(edge_fraction),
        "scale_correction_exponent": float(scale_correction_exponent),
        "temporal_summary": str(temporal_summary),
        "power_temperature": float(power_temperature),
        "valid_timepoints_per_scale": np.asarray(valid_counts, dtype=int),
        "residual_variance": np.square(residual_sd),
        "zero_residual": zero_residual,
        "spectral_centroid_frequency": centroid_frequency,
        "spectral_centroid_period": equivalent_period,
    }
    if return_time_frequency:
        # Reuse the exact CWT and the spectrum's normalization statistics.
        # No temporal pooling occurs in this feature-by-period-by-time block.
        map_power = np.transpose(corrected_power, (1, 0, 2)).copy()
        map_relative = map_power / np.maximum(total[:, :, None], 1e-15)
        map_log = np.log(map_relative + 1e-12)
        map_model = (map_log - lower[:, :, None]) / np.maximum(
            upper[:, :, None] - lower[:, :, None], 1e-12
        )
        map_model = np.clip(map_model, 0.0, 1.0)
        map_model[zero_residual] = model[zero_residual, :, None]
        map_power[zero_residual] = 0.0
        diagnostics["time_frequency_model"] = map_model
        diagnostics["time_frequency_corrected_power"] = map_power
        # Radial scaling preserves complex phase and sign. The same bound is
        # used for both components, unlike component-wise quantile scaling.
        complex_relative = np.transpose(cwt / np.power(
            scales[:, None, None], float(scale_correction_exponent) / 2.0
        ), (1, 0, 2)) / np.sqrt(np.maximum(total[:, :, None], 1e-15))
        complex_relative[zero_residual] = 0.0
        radius = np.abs(complex_relative)
        bound = np.maximum(np.quantile(radius, 0.99, axis=(0, 2)), 1e-12)
        bounded = complex_relative / np.maximum(radius, 1e-15) * np.minimum(
            radius / bound[None, :, None], 1.0
        )
        diagnostics["time_frequency_complex_bounded"] = bounded
        diagnostics["complex_radius_bound"] = bound
        diagnostics["spectrum_scaling_lower"] = lower.ravel()
        diagnostics["spectrum_scaling_upper"] = upper.ravel()
    return model, relative, diagnostics


def _align_adata_to_genes(adata, gene_rows):
    gene_rows = list(map(str, gene_rows))
    adata_var = list(map(str, adata.var_names))
    if all(gene in adata_var for gene in gene_rows):
        return adata[:, gene_rows].copy()
    if len(gene_rows) == adata.n_vars:
        adata_copy = adata.copy()
        adata_copy.var_names = gene_rows
        return adata_copy
    missing = [gene for gene in gene_rows if gene not in adata_var]
    raise ValueError(
        "Trajectory genes do not match AnnData.var_names; missing examples: %s"
        % ", ".join(missing[:5])
    )


def _pca_features_for_genes(adata, gene_rows, n_pca=100, preprocessed=False):
    adata_gene_aligned = _align_adata_to_genes(adata, gene_rows)
    adata_t = adata_gene_aligned.T.copy()
    if adata_t.n_obs == 0:
        raise ValueError("No genes available for PCA feature calculation.")
    if adata_t.n_obs < 2 or adata_t.n_vars < 2:
        return np.zeros((adata_t.n_obs, n_pca), dtype=float)

    if not preprocessed:
        sc.pp.normalize_total(adata_t)
        sc.pp.log1p(adata_t)
    sc.pp.scale(adata_t)
    max_comps = max(1, min(int(n_pca), adata_t.n_obs - 1, adata_t.n_vars - 1))
    sc.tl.pca(adata_t, n_comps=max_comps, svd_solver="auto")
    pca = adata_t.obsm["X_pca"]
    if pca.shape[1] < n_pca:
        pad = np.zeros((pca.shape[0], n_pca - pca.shape[1]), dtype=pca.dtype)
        pca = np.concatenate((pca, pad), axis=1)
    return pca[:, :n_pca]


def frequency_extract(
    trajectory_info,
    adata,
    dataset,
    path_id=1,
    output_npy=None,
    n_smooth=100,
    n_pca=100,
    smooth_k=3,
    wavelet="mexh",
    scales=None,
    threshold=0.01,
    pca_preprocessed=False,
):
    freq_features, gene_rows = _frequency_features_from_trajectory(
        trajectory_info,
        path_id=path_id,
        n_smooth=n_smooth,
        smooth_k=smooth_k,
        wavelet=wavelet,
        scales=scales,
        threshold=threshold,
    )
    pca_features = _pca_features_for_genes(
        adata, gene_rows, n_pca=n_pca, preprocessed=pca_preprocessed
    )
    res = np.concatenate((freq_features, pca_features), axis=1)

    if output_npy is None:
        output_npy = "%s.npy" % dataset
    np.save(output_npy, np.asarray(res[:, :]))
    return res


def frequency_extract_observed_time(
    adata,
    dataset,
    time_key=None,
    path_key=None,
    path_id=1,
    replicate_key=None,
    expression_layer=None,
    time_parser=None,
    time_origin="first",
    min_cells_per_time=1,
    min_replicates_per_time=1,
    cell_agg="mean",
    replicate_agg="mean",
    trajectory_csv=None,
    summary_csv=None,
    output_npy=None,
    provenance_json=None,
    n_smooth=100,
    n_pca=100,
    smooth_k=3,
    wavelet="mexh",
    scales=None,
    threshold=0.01,
    pca_preprocessed=False,
    return_trajectory=False,
):
    """Extract GeneRhythm features from real experimental sampling times.

    This is the preferred entry point for longitudinal or cross-sectional
    time-course experiments with recorded collection times. It never calls a
    trajectory-inference method and rejects pseudotime-like ``time_key`` names.
    """
    if trajectory_csv is None:
        trajectory_csv = "%s_observed_time_trajectory.csv" % dataset
    if summary_csv is None:
        summary_csv = "%s_observed_time_summary.csv" % dataset
    if output_npy is None:
        output_npy = "%s.npy" % dataset
    if provenance_json is None:
        provenance_json = "%s_observed_time_provenance.json" % dataset

    trajectory_info, summary = format_observed_time(
        adata,
        time_key=time_key,
        path_key=path_key,
        replicate_key=replicate_key,
        expression_layer=expression_layer,
        time_parser=time_parser,
        time_origin=time_origin,
        min_cells_per_time=min_cells_per_time,
        min_replicates_per_time=min_replicates_per_time,
        cell_agg=cell_agg,
        replicate_agg=replicate_agg,
        dataset=dataset,
        save_csv=True,
        output_csv=trajectory_csv,
        output_summary_csv=summary_csv,
        return_summary=True,
    )
    result = frequency_extract(
        trajectory_info,
        adata,
        dataset,
        path_id=path_id,
        output_npy=output_npy,
        n_smooth=n_smooth,
        n_pca=n_pca,
        smooth_k=smooth_k,
        wavelet=wavelet,
        scales=scales,
        threshold=threshold,
        pca_preprocessed=pca_preprocessed,
    )

    provenance = {
        "dataset": dataset,
        "time_source": "observed",
        "time_key": trajectory_info.attrs.get("time_key"),
        "time_parser": trajectory_info.attrs.get("time_parser"),
        "time_origin": trajectory_info.attrs.get("time_origin"),
        "path_key": trajectory_info.attrs.get("path_key"),
        "replicate_key": trajectory_info.attrs.get("replicate_key"),
        "replicate_balanced": bool(trajectory_info.attrs.get("replicate_balanced")),
        "pseudotime_used": False,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_observed_points": int(len(summary)),
        "n_unique_times": int(summary["time"].nunique()),
        "n_paths": int(summary["path"].nunique()),
        "trajectory_csv": os.fspath(trajectory_csv),
        "summary_csv": os.fspath(summary_csv),
        "output_npy": os.fspath(output_npy),
    }
    with open(provenance_json, "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True)
        handle.write("\n")

    if return_trajectory:
        return result, trajectory_info, summary
    return result


def _default_velocity_expression_layer(adata, preferred=None):
    if preferred is not None:
        return preferred
    for layer in ("Ms", "spliced", "X_spliced"):
        if layer in adata.layers:
            return layer
    return None


def frequency_extract_scvelo(
    adata,
    dataset,
    mode="dynamical",
    time_key=None,
    path_key=None,
    path_id=1,
    expression_layer=None,
    n_top_genes=None,
    min_shared_counts=20,
    n_pcs=30,
    n_neighbors=30,
    max_iter=10,
    n_jobs=None,
    n_bins=20,
    min_cells_per_bin=1,
    agg="mean",
    save_trajectory=True,
    trajectory_csv=None,
    output_npy=None,
    copy=True,
    return_adata=False,
    **kwargs,
):
    """
    Infer RNA-velocity trajectory with scVelo and extract frequency features.

    ``adata`` must contain ``spliced`` and ``unspliced`` layers. In dynamical
    mode this wrapper uses ``latent_time`` when available and otherwise falls
    back to ``velocity_pseudotime``.
    """
    try:
        import scvelo as scv
    except ImportError as exc:
        raise ImportError("frequency_extract_scvelo requires scvelo.") from exc

    required_layers = ("spliced", "unspliced")
    missing_layers = [layer for layer in required_layers if layer not in adata.layers]
    if missing_layers:
        raise ValueError(
            "scVelo requires AnnData layers %s; missing %s."
            % (required_layers, missing_layers)
        )

    adata_v = adata.copy() if copy else adata
    scv.pp.filter_and_normalize(
        adata_v, min_shared_counts=min_shared_counts, n_top_genes=n_top_genes
    )
    scv.pp.moments(adata_v, n_pcs=n_pcs, n_neighbors=n_neighbors)

    velocity_kwargs = kwargs.pop("velocity_kwargs", {})
    if mode == "dynamical":
        recover_kwargs = kwargs.pop("recover_dynamics_kwargs", {})
        recover_kwargs.setdefault("max_iter", max_iter)
        if n_jobs is not None:
            recover_kwargs.setdefault("n_jobs", n_jobs)
        scv.tl.recover_dynamics(adata_v, **recover_kwargs)

    scv.tl.velocity(adata_v, mode=mode, **velocity_kwargs)
    graph_kwargs = kwargs.pop("velocity_graph_kwargs", {})
    if n_jobs is not None:
        graph_kwargs.setdefault("n_jobs", n_jobs)
    scv.tl.velocity_graph(adata_v, **graph_kwargs)
    scv.tl.velocity_pseudotime(adata_v)

    if mode == "dynamical":
        try:
            scv.tl.latent_time(adata_v)
        except Exception:
            pass

    if time_key is None:
        time_key = "latent_time" if "latent_time" in adata_v.obs else "velocity_pseudotime"

    trajectory_info = frequency_extract_format(
        adata_v,
        dataset=dataset,
        time_key=time_key,
        path_key=path_key,
        expression_layer=_default_velocity_expression_layer(adata_v, expression_layer),
        n_bins=n_bins,
        min_cells_per_bin=min_cells_per_bin,
        agg=agg,
        save_csv=save_trajectory,
        output_csv=trajectory_csv,
    )
    res = frequency_extract(
        trajectory_info,
        adata_v,
        dataset,
        path_id=path_id,
        output_npy=output_npy,
    )
    if return_adata:
        return res, trajectory_info, adata_v
    return res


def _ensure_umap_for_celldancer(adata, embedding_key):
    if embedding_key in adata.obsm:
        return
    adata_tmp = adata.copy()
    sc.pp.normalize_total(adata_tmp)
    sc.pp.log1p(adata_tmp)
    sc.tl.pca(adata_tmp)
    sc.pp.neighbors(adata_tmp)
    sc.tl.umap(adata_tmp)
    adata.obsm[embedding_key] = adata_tmp.obsm["X_umap"]


def _celldancer_dataframe_from_adata(
    adata,
    cdutil,
    us_para=None,
    cell_type_key=None,
    embedding_key="X_umap",
    save_path=None,
):
    adata_cd = adata.copy()
    if us_para is None:
        if "unspliced" in adata_cd.layers and "spliced" in adata_cd.layers:
            us_para = ["unspliced", "spliced"]
        elif "Mu" in adata_cd.layers and "Ms" in adata_cd.layers:
            us_para = ["Mu", "Ms"]
        else:
            raise ValueError(
                "cellDancer conversion requires unspliced/spliced or Mu/Ms layers."
            )

    if cell_type_key is None or cell_type_key not in adata_cd.obs:
        cell_type_key = "__cell_type"
        adata_cd.obs[cell_type_key] = "cell"

    _ensure_umap_for_celldancer(adata_cd, embedding_key)
    if save_path is None:
        save_path = "cellDancer_input.csv"

    return cdutil.adata_to_df_with_embed(
        adata_cd,
        us_para=us_para,
        cell_type_para=cell_type_key,
        embed_para=embedding_key,
        save_path=save_path,
    )


def frequency_extract_celldancer(
    adata_or_df,
    dataset,
    adata=None,
    gene_list=None,
    time_key="pseudotime",
    path_key=None,
    path_id=1,
    cell_key="cellID",
    gene_key="gene_name",
    value_key="splice",
    us_para=None,
    cell_type_key=None,
    embedding_key="X_umap",
    n_bins=20,
    min_cells_per_bin=1,
    agg="mean",
    velocity_kwargs=None,
    projection_kwargs=None,
    pseudotime_kwargs=None,
    save_trajectory=True,
    trajectory_csv=None,
    output_npy=None,
    return_intermediate=False,
):
    """
    Infer trajectory with cellDancer, format it, and extract frequency features.

    ``adata_or_df`` may be an AnnData object or a cellDancer-style long table.
    For long-table input, pass ``adata`` if PCA features should come from the
    original AnnData; otherwise they are computed from splice expression in the
    table.
    """
    try:
        import celldancer as cd
        import celldancer.utilities as cdutil
    except ImportError as exc:
        raise ImportError("frequency_extract_celldancer requires celldancer.") from exc

    velocity_kwargs = {} if velocity_kwargs is None else dict(velocity_kwargs)
    projection_kwargs = {} if projection_kwargs is None else dict(projection_kwargs)
    pseudotime_kwargs = {} if pseudotime_kwargs is None else dict(pseudotime_kwargs)

    if _is_anndata(adata_or_df):
        adata_for_frequency = adata_or_df
        input_df = _celldancer_dataframe_from_adata(
            adata_or_df,
            cdutil,
            us_para=us_para,
            cell_type_key=cell_type_key,
            embedding_key=embedding_key,
            save_path="%s_celldancer_input.csv" % dataset,
        )
    else:
        input_df = _load_trajectory_frame(adata_or_df)
        adata_for_frequency = adata

    if gene_list is None:
        gene_list = list(pd.unique(input_df[gene_key])) if gene_key in input_df else None

    loss_df, celldancer_df = cd.velocity(input_df, gene_list=gene_list, **velocity_kwargs)
    celldancer_df = cd.compute_cell_velocity(celldancer_df, **projection_kwargs)

    if not pseudotime_kwargs:
        pseudotime_kwargs.update(
            {
                "grid": (30, 30),
                "dt": 0.05,
                "t_total": 200,
                "n_repeats": 10,
                "n_jobs": -1,
                "speed_up": (60, 60),
                "n_paths": 5,
            }
        )
    pseudo_result = cd.pseudo_time(celldancer_df, **pseudotime_kwargs)
    if isinstance(pseudo_result, pd.DataFrame):
        celldancer_df = pseudo_result
    elif isinstance(pseudo_result, (tuple, list)):
        frames = [item for item in pseudo_result if isinstance(item, pd.DataFrame)]
        if frames:
            celldancer_df = frames[-1]

    if adata_for_frequency is None:
        adata_for_frequency = _adata_from_long_frame(
            celldancer_df,
            cell_key=cell_key,
            gene_key=gene_key,
            value_key=value_key,
            agg=agg,
        )

    trajectory_info = frequency_extract_format(
        celldancer_df,
        dataset=dataset,
        time_key=time_key,
        path_key=path_key,
        cell_key=cell_key,
        gene_key=gene_key,
        value_key=value_key,
        n_bins=n_bins,
        min_cells_per_bin=min_cells_per_bin,
        agg=agg,
        save_csv=save_trajectory,
        output_csv=trajectory_csv,
    )
    res = frequency_extract(
        trajectory_info,
        adata_for_frequency,
        dataset,
        path_id=path_id,
        output_npy=output_npy,
    )

    if return_intermediate:
        return res, trajectory_info, celldancer_df, loss_df
    return res


def _run_veloagent(adata, runner=None, runner_kwargs=None, model_kwargs=None):
    runner_kwargs = {} if runner_kwargs is None else dict(runner_kwargs)
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    if runner is not None:
        return runner(adata, **runner_kwargs)

    try:
        import veloagent
    except ImportError as exc:
        raise ImportError(
            "frequency_extract_veloagent requires veloagent or a custom runner."
        ) from exc

    for name in ("run", "fit_transform", "fit"):
        if hasattr(veloagent, name):
            return getattr(veloagent, name)(adata, **runner_kwargs)

    if hasattr(veloagent, "VeloAgent"):
        model = veloagent.VeloAgent(**model_kwargs)
        for name in ("fit_transform", "run", "fit"):
            if hasattr(model, name):
                result = getattr(model, name)(adata, **runner_kwargs)
                return adata if result is None else result

    raise AttributeError(
        "Could not find a supported VeloAgent entry point. Pass runner=callable "
        "that returns an AnnData/DataFrame or mutates the AnnData with pseudotime."
    )


def _extract_veloagent_result(result, fallback_adata):
    if result is None:
        return fallback_adata
    if _is_anndata(result) or isinstance(result, pd.DataFrame) or isinstance(result, str):
        return result
    if isinstance(result, (tuple, list)):
        for item in result:
            if _is_anndata(item):
                return item
        for item in result:
            if isinstance(item, pd.DataFrame):
                return item
    if isinstance(result, dict):
        for key in ("adata", "annData", "trajectory", "trajectory_info"):
            if key in result:
                return result[key]
        if "pseudotime" in result:
            fallback_adata.obs["pseudotime"] = result["pseudotime"]
            if "path" in result:
                fallback_adata.obs["path"] = result["path"]
            return fallback_adata
    return fallback_adata


def frequency_extract_veloagent(
    adata,
    dataset,
    runner=None,
    runner_kwargs=None,
    model_kwargs=None,
    time_key=None,
    path_key=None,
    path_id=1,
    expression_layer=None,
    n_bins=20,
    min_cells_per_bin=1,
    agg="mean",
    save_trajectory=True,
    trajectory_csv=None,
    output_npy=None,
    copy=True,
    return_intermediate=False,
):
    """
    Run VeloAgent trajectory inference and extract frequency features.

    VeloAgent's public Python API is still evolving, so this wrapper supports
    automatic discovery of common entry points and a custom
    ``runner(adata, **runner_kwargs)`` callable. The runner may return an
    AnnData, a trajectory DataFrame, or mutate ``adata.obs`` in place.
    """
    adata_va = adata.copy() if copy else adata
    result = _run_veloagent(
        adata_va,
        runner=runner,
        runner_kwargs=runner_kwargs,
        model_kwargs=model_kwargs,
    )
    trajectory_source = _extract_veloagent_result(result, adata_va)

    if _is_anndata(trajectory_source):
        time_key = _pick_existing_key(
            trajectory_source.obs, time_key, TIME_KEY_CANDIDATES, "time_key"
        )
        if time_key is None:
            raise ValueError(
                "VeloAgent output does not contain a recognized pseudotime column; "
                "pass time_key explicitly."
            )
        trajectory_info = frequency_extract_format(
            trajectory_source,
            dataset=dataset,
            time_key=time_key,
            path_key=path_key,
            expression_layer=_default_velocity_expression_layer(
                trajectory_source, expression_layer
            ),
            n_bins=n_bins,
            min_cells_per_bin=min_cells_per_bin,
            agg=agg,
            save_csv=save_trajectory,
            output_csv=trajectory_csv,
        )
        adata_for_frequency = trajectory_source
    else:
        trajectory_info = frequency_extract_format(
            trajectory_source,
            adata=adata_va,
            dataset=dataset,
            time_key=time_key,
            path_key=path_key,
            expression_layer=expression_layer,
            n_bins=n_bins,
            min_cells_per_bin=min_cells_per_bin,
            agg=agg,
            save_csv=save_trajectory,
            output_csv=trajectory_csv,
        )
        adata_for_frequency = adata_va

    res = frequency_extract(
        trajectory_info,
        adata_for_frequency,
        dataset,
        path_id=path_id,
        output_npy=output_npy,
    )
    if return_intermediate:
        return res, trajectory_info, trajectory_source
    return res


def frequency_extract_spatial(adata, dataset, start, end):
    spatial_coords = adata.obsm["spatial"]

    num_points = 10
    distances = np.linspace(0, 1, num_points)
    center_points = np.array([start + d * (end - start) for d in distances])

    trajectory_means = []
    for point in center_points:
        distances = pairwise_distances([point], spatial_coords)[0]
        nearest_indices = np.argsort(distances)[:100]
        mean_count = np.mean(_to_dense_array(adata.X[nearest_indices, :]), axis=0)
        trajectory_means.append(mean_count)

    trajectory_array = np.array(trajectory_means)
    x = np.arange(trajectory_array.shape[0])
    x_smooth = np.linspace(start=x.min(), stop=x.max(), num=100)
    y_smooth = make_interp_spline(x, trajectory_array, k=3)(x_smooth)

    wavelet = "mexh"
    scales = np.arange(1, 51)
    dt = x_smooth[1] - x_smooth[0]
    coeffs, _ = pywt.cwt(y_smooth.transpose(), scales, wavelet, sampling_period=dt)
    coeffs_thresh = pywt.threshold(coeffs, 0.01, mode="soft")

    yf_smooth = np.sum(coeffs_thresh, axis=2).T
    yf_info = np.abs(yf_smooth)
    yf_den = yf_info.max(axis=1)
    yf_den[yf_den == 0] = 1.0
    yf_info = yf_info / yf_den[:, None]

    y_info = y_smooth.transpose()
    y_den = y_info.max(axis=1)
    y_den[y_den == 0] = 1.0
    y_info = y_info / y_den[:, None]
    res = np.concatenate((y_info, yf_info), axis=1)

    pca_features = _pca_features_for_genes(adata, adata.var_names, n_pca=100)
    res = np.concatenate((res, pca_features), axis=1)

    np.save(dataset + ".npy", np.asarray(res[:, :]))
    return res
