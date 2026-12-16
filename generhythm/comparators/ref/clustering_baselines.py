"""Adapters for the original GeneRhythm gene-module comparators.

All adapters return one label per input feature.  Methods that natively leave
features unassigned use the explicit ``UNASSIGNED`` label; they are never
silently dropped from the common-space benchmark.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Optional

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from benchmarking import leiden_default_clustering


UNASSIGNED = "unassigned"


@dataclass
class BaselineClusteringResult:
    labels: np.ndarray
    diagnostics: dict
    native_representation: Optional[np.ndarray] = None


def _validate_inputs(matrix: np.ndarray, feature_names: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(matrix, dtype=float)
    names = np.asarray(feature_names, dtype=str)
    if values.ndim != 2 or values.shape[0] != len(names):
        raise ValueError("matrix must be feature-by-observation and match feature_names")
    if len(np.unique(names)) != len(names):
        raise ValueError("feature_names must be unique")
    if not np.isfinite(values).all():
        raise ValueError("baseline input matrix must be finite")
    return values, names


def _coverage_diagnostics(labels: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=str)
    assigned = labels != UNASSIGNED
    assigned_groups = np.unique(labels[assigned])
    all_groups, counts = np.unique(labels, return_counts=True)
    return {
        "n_input_features": int(len(labels)),
        "n_assigned_features": int(assigned.sum()),
        "assigned_fraction": float(assigned.mean()),
        "n_native_clusters": int(len(assigned_groups)),
        "n_evaluation_clusters_including_unassigned": int(len(all_groups)),
        "cluster_sizes_including_unassigned": {
            str(group): int(count) for group, count in zip(all_groups, counts)
        },
        "cluster_count_was_predefined": False,
    }


def run_clust(
    feature_by_observation: np.ndarray,
    feature_names: np.ndarray,
    work_dir: Path,
    *,
    tightness: float = 1.0,
) -> BaselineClusteringResult:
    """Run official Clust with its automatic cluster-count workflow."""
    matrix, names = _validate_inputs(feature_by_observation, feature_names)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / "clust_input.tsv"
    output_path = work_dir / "official_output"
    if output_path.exists():
        shutil.rmtree(output_path)
    table = pd.DataFrame(matrix, columns=[f"obs_{i + 1}" for i in range(matrix.shape[1])])
    table.insert(0, "ID", names)
    table.to_csv(input_path, sep="\t", index=False)
    command = [
        sys.executable,
        "-m",
        "clust",
        str(input_path),
        "-o",
        str(output_path),
        "-t",
        str(float(tightness)),
    ]
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(work_dir / "mpl-cache"))
    env.setdefault("XDG_CACHE_HOME", str(work_dir / "xdg-cache"))
    completed = subprocess.run(command, check=True, text=True, capture_output=True, env=env)
    cluster_file = output_path / "Clusters_Objects.tsv"
    labels = np.full(len(names), UNASSIGNED, dtype=object)
    name_to_index = {name: index for index, name in enumerate(names)}
    if cluster_file.exists() and cluster_file.stat().st_size:
        clusters = pd.read_csv(cluster_file, sep="\t", header=None, dtype=str).fillna("")
        for cluster_index, column in enumerate(clusters.columns):
            for name in clusters.iloc[2:, column].astype(str):
                if name and name in name_to_index:
                    labels[name_to_index[name]] = f"cluster_{cluster_index}"
    diagnostics = {
        "method": "Clust",
        "implementation": "BaselAbujamous/clust",
        "version": version("clust"),
        "tightness": float(tightness),
        "normalisation": "official automatic default",
        "minimum_cluster_size": 11,
        "command": command,
        "stdout_tail": completed.stdout[-2000:],
        **_coverage_diagnostics(labels),
    }
    (work_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    return BaselineClusteringResult(labels.astype(str), diagnostics)


def run_wgcna(
    feature_by_observation: np.ndarray,
    feature_names: np.ndarray,
    work_dir: Path,
    *,
    r_script: Path,
    rscript_executable: str = "Rscript",
) -> BaselineClusteringResult:
    """Run official WGCNA automatic dynamic-tree module detection."""
    matrix, names = _validate_inputs(feature_by_observation, feature_names)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    input_path = work_dir / "wgcna_input.tsv"
    output_path = work_dir / "wgcna_modules.tsv"
    diagnostics_path = work_dir / "wgcna_diagnostics.json"
    table = pd.DataFrame(matrix, columns=[f"obs_{i + 1}" for i in range(matrix.shape[1])])
    table.insert(0, "feature", names)
    table.to_csv(input_path, sep="\t", index=False)
    command = [
        rscript_executable,
        str(r_script),
        str(input_path),
        str(output_path),
        str(diagnostics_path),
    ]
    env = os.environ.copy()
    completed = subprocess.run(command, check=True, text=True, capture_output=True, env=env)
    modules = pd.read_csv(output_path, sep="\t").set_index("feature")
    labels = np.asarray(
        [UNASSIGNED if name not in modules.index or modules.loc[name, "module"] == "grey"
         else f"module_{modules.loc[name, 'module']}" for name in names],
        dtype=str,
    )
    native = json.loads(diagnostics_path.read_text())
    diagnostics = {
        "method": "WGCNA",
        "implementation": "CRAN WGCNA::blockwiseModules",
        "stdout_tail": completed.stdout[-2000:],
        **native,
        **_coverage_diagnostics(labels),
    }
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2))
    return BaselineClusteringResult(labels, diagnostics)


def scstem_labels_from_tables(feature_names, profiles, genes):
    """Map STEM's uppercased gene IDs back to original IDs, fail on collisions."""
    names = np.asarray(feature_names).astype(str)
    normalized = [name.strip().upper() for name in names]
    if len(set(normalized)) != len(normalized):
        raise ValueError("scSTEM gene names collide after native uppercase normalization")
    profile_to_cluster = dict(zip(profiles["Profile ID"].astype(str),
                                  profiles["Cluster (-1 non-significant)"]))
    name_to_index = {name: index for index, name in enumerate(normalized)}
    labels = np.full(len(names), UNASSIGNED, dtype=object)
    for _, row in genes.iterrows():
        name = str(row[genes.columns[0]]).strip().upper()
        profile = str(row["Profile"]).split(";")[0]
        cluster = profile_to_cluster.get(profile, -1)
        if name in name_to_index and pd.notna(cluster) and int(cluster) >= 0:
            labels[name_to_index[name]] = f"cluster_{int(cluster)}"
    return labels.astype(str)


def run_scstem(
    feature_by_observation: np.ndarray,
    feature_names: np.ndarray,
    work_dir: Path,
    *,
    stem_jar: Path,
    settings_template: Path,
    xvfb_run: Optional[str] = None,
    java_executable: Optional[str] = None,
    random_seed: Optional[int] = None,
) -> BaselineClusteringResult:
    """Run the official scSTEM-modified STEM jar in headless batch mode."""
    matrix, names = _validate_inputs(feature_by_observation, feature_names)
    work_dir = Path(work_dir)
    input_dir, output_dir = work_dir / "batch_input", work_dir / "batch_output"
    if input_dir.exists():
        shutil.rmtree(input_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    input_dir.mkdir(parents=True)
    output_dir.mkdir(parents=True)
    seed_provenance = None
    if random_seed is not None:
        from scstem_seed import seeded_scstem_jar
        seeded_jar = work_dir / "scSTEM_seeded.jar"
        seed_provenance = seeded_scstem_jar(Path(stem_jar), seeded_jar, random_seed)
        stem_jar = seeded_jar
    data_path = work_dir / "scstem_expression.tsv"
    table = pd.DataFrame(matrix, columns=[f"obs_{i + 1}" for i in range(matrix.shape[1])])
    table.insert(0, "gene", names)
    table.to_csv(data_path, sep="\t", index=False)
    settings = Path(settings_template).read_text().splitlines()
    for index, line in enumerate(settings):
        if line.startswith("Data_File\t"):
            settings[index] = f"Data_File\t{data_path.resolve()}"
        elif line.startswith("Gene_Annotation_Source\t"):
            settings[index] = "Gene_Annotation_Source\tNo annotations"
    settings_path = input_dir / "generhythm_scstem.settings"
    settings_path.write_text("\n".join(settings) + "\n")
    if java_executable is None:
        java_executable = shutil.which("java")
        if java_executable is None:
            compute_canada_java = Path(
                os.environ.get("JAVA_BIN", "java")
            )
            java_executable = str(compute_canada_java) if compute_canada_java.exists() else "java"
    java_command = [
        java_executable, "-Xmx" + os.environ.get("GR_SCSTEM_JAVA_HEAP", "4g"), "-jar", str(Path(stem_jar).resolve()),
        "-b", str(input_dir.resolve()), str(output_dir.resolve()),
    ]
    if xvfb_run is None:
        xvfb_run = shutil.which("xvfb-run")
        if xvfb_run is None:
            compute_canada_xvfb = Path(
                os.environ.get("XVFB_RUN_BIN", "xvfb-run")
            )
            xvfb_run = str(compute_canada_xvfb) if compute_canada_xvfb.exists() else None
    command = ([xvfb_run, "-a"] if xvfb_run else []) + java_command
    completed = subprocess.run(command, check=False, text=True, capture_output=True)
    (work_dir / "native_stdout.txt").write_text(completed.stdout)
    (work_dir / "native_stderr.txt").write_text(completed.stderr)
    completed.check_returncode()
    profile_path = output_dir / "generhythm_scstem_profiletable.txt"
    gene_path = output_dir / "generhythm_scstem_genetable.txt"
    if not profile_path.exists() or not gene_path.exists():
        raise RuntimeError("scSTEM batch output did not contain profile and gene tables")
    profiles = pd.read_csv(profile_path, sep="\t")
    genes = pd.read_csv(gene_path, sep="\t", dtype=str)
    labels = scstem_labels_from_tables(names, profiles, genes)
    diagnostics = {
        "method": "scSTEM",
        "implementation": "alexQiSong/scSTEM-STEM-java",
        "mode": "official STEM model profiles, headless batch",
        "settings": "official scSTEM template",
        "seed_provenance": seed_provenance,
        "gene_id_mapping": "native uppercase normalization; input spelling retained; collisions rejected",
        "command": command,
        "stdout_tail": completed.stdout[-2000:],
        **_coverage_diagnostics(labels),
    }
    (work_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    return BaselineClusteringResult(labels.astype(str), diagnostics)


def run_scnet(
    feature_by_observation: np.ndarray,
    feature_names: np.ndarray,
    work_dir: Path,
    *,
    species: str,
    max_epoch: int = 150,
    project_name: str = "generhythm_benchmark",
) -> BaselineClusteringResult:
    """Run official scNET on observation-level profiles, then default Leiden.

    scNET is not an input-matched temporal method: it consumes an AnnData
    matrix and its packaged human PPI prior.  The adapter retains this native
    prior and reports PPI coverage.  It must therefore be presented separately
    from the common-input comparator panel.
    """
    matrix, names = _validate_inputs(feature_by_observation, feature_names)
    values = matrix.T.copy()
    minima = values.min(axis=0)
    values[:, minima < 0] -= minima[minima < 0]
    obj = ad.AnnData(X=values.astype(np.float32))
    obj.var_names = names
    obj.obs_names = [f"observation_{i + 1}" for i in range(values.shape[0])]
    obj.raw = obj.copy()
    n_pcs = max(1, min(15, obj.n_obs - 2, obj.n_vars - 1))
    n_neighbors = max(2, min(25, obj.n_obs - 1))
    sc.pp.pca(obj, n_comps=n_pcs)
    sc.pp.neighbors(obj, n_neighbors=n_neighbors, n_pcs=n_pcs)
    import scNET

    scNET.delete_project(project_name)
    scNET.run_scNET(
        obj,
        pre_processing_flag=False,
        human_flag=str(species).lower() in {"human", "homo_sapiens", "homo sapiens"},
        number_of_batches=max(1, min(3, obj.n_obs)),
        split_cells=False,
        max_epoch=int(max_epoch),
        model_name=project_name,
        save_model_flag=False,
        bbknn_flag=True,
    )
    embedded_genes, _, node_features, _ = scNET.load_embeddings(project_name)
    embedded_names = node_features.index.astype(str).to_numpy()
    embedded_labels, leiden_diagnostics = leiden_default_clustering(embedded_genes)
    labels = np.full(len(names), UNASSIGNED, dtype=object)
    name_to_index = {name: index for index, name in enumerate(names)}
    for name, label in zip(embedded_names, embedded_labels):
        if name in name_to_index:
            labels[name_to_index[name]] = f"cluster_{int(label)}"
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(work_dir / "scnet_gene_embedding.npy", embedded_genes)
    pd.DataFrame({"feature": embedded_names, "native_cluster": embedded_labels}).to_csv(
        work_dir / "scnet_embedded_feature_clusters.tsv", sep="\t", index=False
    )
    diagnostics = {
        "method": "scNET",
        "implementation": "madilabcode/scNET",
        "version": version("scnet"),
        "input_adapter": "ordered pseudobulk observations represented as AnnData observations",
        "uses_packaged_ppi": True,
        "ppi_note": "method-native PPI; excluded from pathway validation inputs",
        "species_casing_mode": species,
        "max_epoch": int(max_epoch),
        "n_pcs": int(n_pcs),
        "n_neighbors": int(n_neighbors),
        "embedding_shape": list(embedded_genes.shape),
        "embedding_leiden": leiden_diagnostics,
        **_coverage_diagnostics(labels),
    }
    (work_dir / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    scNET.delete_project(project_name)
    return BaselineClusteringResult(labels.astype(str), diagnostics, embedded_genes)
