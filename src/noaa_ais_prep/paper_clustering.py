from __future__ import annotations

import argparse
import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_common import cluster_label_stats, get_paper_output_paths
from noaa_ais_prep.utils import configure_logging, write_json

LOGGER = logging.getLogger(__name__)


def compute_eps_from_kdist(group_distances: pd.DataFrame, quantile: float, k: int = 3) -> float | None:
    if group_distances.empty:
        return None

    neighbor_k: list[float] = []
    for _, group in group_distances.groupby("trajectory_id_left", sort=False):
        distances = np.sort(group["dtw_distance"].to_numpy(dtype=float))
        if distances.size >= k:
            neighbor_k.append(float(distances[k - 1]))
    if not neighbor_k:
        return None
    return float(np.quantile(np.asarray(neighbor_k, dtype=float), quantile))


def build_eps_neighbors(group_ids: list[str], group_distances: pd.DataFrame, eps: float) -> dict[str, set[str]]:
    neighbors = {trajectory_id: {trajectory_id} for trajectory_id in group_ids}
    if group_distances.empty:
        return neighbors
    filtered = group_distances.loc[group_distances["dtw_distance"] <= eps]
    for row in filtered.itertuples(index=False):
        neighbors[str(row.trajectory_id_left)].add(str(row.trajectory_id_right))
    return neighbors


def sparse_dbscan(group_ids: list[str], group_distances: pd.DataFrame, eps: float, min_samples: int) -> dict[str, int]:
    if not group_ids:
        return {}

    labels = {trajectory_id: -1 for trajectory_id in group_ids}
    neighbors = build_eps_neighbors(group_ids=group_ids, group_distances=group_distances, eps=eps)
    visited: set[str] = set()
    cluster_index = 0

    for trajectory_id in group_ids:
        if trajectory_id in visited:
            continue
        visited.add(trajectory_id)
        neighborhood = neighbors.get(trajectory_id, {trajectory_id})
        if len(neighborhood) < min_samples:
            labels[trajectory_id] = -1
            continue

        labels[trajectory_id] = cluster_index
        queue = deque(sorted(neighborhood))
        queued = set(queue)
        while queue:
            neighbor_id = queue.popleft()
            if neighbor_id not in visited:
                visited.add(neighbor_id)
                neighbor_neighbors = neighbors.get(neighbor_id, {neighbor_id})
                if len(neighbor_neighbors) >= min_samples:
                    for candidate_id in sorted(neighbor_neighbors):
                        if candidate_id not in queued:
                            queue.append(candidate_id)
                            queued.add(candidate_id)
            if labels.get(neighbor_id, -1) == -1:
                labels[neighbor_id] = cluster_index
        cluster_index += 1

    return labels


def summarize_cluster_run(labels: dict[str, int], min_cluster_count: int, min_clustered_fraction: float) -> dict[str, Any]:
    series = pd.Series(labels, dtype="int64")
    non_noise = series[series >= 0]
    cluster_count = int(non_noise.nunique())
    clustered_fraction = float((series >= 0).mean()) if not series.empty else 0.0
    is_acceptable = cluster_count >= min_cluster_count and clustered_fraction >= min_clustered_fraction
    return {
        "cluster_count": cluster_count,
        "clustered_fraction": clustered_fraction,
        "is_acceptable": is_acceptable,
    }


def cluster_single_type_group(
    group_summaries: pd.DataFrame,
    group_distances: pd.DataFrame,
    config: PaperMethodConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    type_group = str(group_summaries["trajectory_type_group"].iloc[0]) if not group_summaries.empty else "Unknown"
    group_ids = group_summaries["trajectory_id"].astype(str).tolist()
    base_output = group_summaries[["trajectory_id", "MMSI", "trajectory_type_group"]].copy()
    base_output["cluster_id"] = pd.Series(dtype="object")
    base_output["is_noise"] = True
    base_output["cluster_size"] = 0
    base_output["eps_used"] = np.nan
    base_output["min_samples_used"] = config.dbscan_min_samples

    if len(group_ids) < config.dbscan_min_samples or group_distances.empty:
        return base_output, {
            "trajectory_type_group": type_group,
            "eps_used": None,
            "cluster_count": 0,
            "clustered_fraction": 0.0,
            "fallback_used": False,
            "num_trajectories": int(len(group_ids)),
        }

    fallback_used = False
    eps = compute_eps_from_kdist(group_distances, quantile=config.dbscan_eps_quantile, k=3)
    if eps is None:
        return base_output, {
            "trajectory_type_group": type_group,
            "eps_used": None,
            "cluster_count": 0,
            "clustered_fraction": 0.0,
            "fallback_used": False,
            "num_trajectories": int(len(group_ids)),
        }

    labels = sparse_dbscan(group_ids, group_distances, eps=eps, min_samples=config.dbscan_min_samples)
    run_summary = summarize_cluster_run(
        labels,
        min_cluster_count=config.dbscan_min_cluster_count,
        min_clustered_fraction=config.dbscan_min_clustered_fraction,
    )
    if not run_summary["is_acceptable"]:
        fallback_eps = compute_eps_from_kdist(group_distances, quantile=config.dbscan_eps_fallback_quantile, k=3)
        if fallback_eps is not None and fallback_eps != eps:
            fallback_used = True
            eps = fallback_eps
            labels = sparse_dbscan(group_ids, group_distances, eps=eps, min_samples=config.dbscan_min_samples)
            run_summary = summarize_cluster_run(
                labels,
                min_cluster_count=config.dbscan_min_cluster_count,
                min_clustered_fraction=config.dbscan_min_clustered_fraction,
            )

    cluster_sizes = pd.Series(labels).value_counts()
    cluster_map: dict[str, str | None] = {}
    size_map: dict[str, int] = {}
    for trajectory_id, label in labels.items():
        if label < 0:
            cluster_map[trajectory_id] = None
            size_map[trajectory_id] = 0
        else:
            cluster_map[trajectory_id] = f"{type_group}:{label}"
            size_map[trajectory_id] = int(cluster_sizes[label])

    output = base_output.copy()
    output["cluster_id"] = output["trajectory_id"].map(cluster_map)
    output["is_noise"] = output["cluster_id"].isna()
    output["cluster_size"] = output["trajectory_id"].map(size_map).fillna(0).astype(int)
    output["eps_used"] = eps
    output["min_samples_used"] = config.dbscan_min_samples

    return output, {
        "trajectory_type_group": type_group,
        "eps_used": eps,
        "cluster_count": int(run_summary["cluster_count"]),
        "clustered_fraction": float(run_summary["clustered_fraction"]),
        "fallback_used": fallback_used,
        "num_trajectories": int(len(group_ids)),
    }


def cluster_sparse_dtw_distances(
    summaries: pd.DataFrame,
    distances: pd.DataFrame,
    config: PaperMethodConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    group_outputs: list[pd.DataFrame] = []
    group_summaries: list[dict[str, Any]] = []

    for trajectory_type_group, group_summaries_df in summaries.groupby("trajectory_type_group", sort=False):
        group_distances = distances.loc[distances["trajectory_type_group"].eq(trajectory_type_group)].copy()
        clustered_group, summary = cluster_single_type_group(
            group_summaries=group_summaries_df.copy(),
            group_distances=group_distances,
            config=config,
        )
        group_outputs.append(clustered_group)
        group_summaries.append(summary)

    clusters = pd.concat(group_outputs, ignore_index=True) if group_outputs else pd.DataFrame()
    clusters = clusters.sort_values(["trajectory_type_group", "trajectory_id"], kind="stable").reset_index(drop=True)
    summary = {
        "group_summaries": group_summaries,
        **cluster_label_stats(clusters),
        "num_trajectories": int(clusters.shape[0]),
        "num_unique_mmsi": int(clusters["MMSI"].nunique()) if not clusters.empty else 0,
    }
    return clusters, summary


def cluster_and_save_trajectories(
    output_dir: Path,
    config: PaperMethodConfig,
    overwrite: bool = False,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if paths["clusters_path"].exists() and paths["cluster_summary_path"].exists() and not overwrite:
        LOGGER.info("Using existing paper-method cluster outputs in %s", output_dir)
        return {
            "clusters_path": paths["clusters_path"],
            "cluster_summary_path": paths["cluster_summary_path"],
        }

    summaries = pd.read_parquet(paths["summaries_path"])
    distances = pd.read_parquet(paths["dtw_distances_path"])
    clusters, summary = cluster_sparse_dtw_distances(summaries=summaries, distances=distances, config=config)
    clusters.to_parquet(paths["clusters_path"], index=False)
    write_json(paths["cluster_summary_path"], summary)
    LOGGER.info("Saved trajectory clusters to %s", paths["clusters_path"])
    return {
        "clusters_path": paths["clusters_path"],
        "cluster_summary_path": paths["cluster_summary_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cluster paper-method trajectories with sparse DTW DBSCAN.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="Paper-method output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute clustering even if outputs exist.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, PaperMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    if paper_config.output_dir != output_dir:
        paper_config = PaperMethodConfig(**{**paper_config.__dict__, "output_dir": output_dir})
    return output_dir, paper_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    output_dir, config = _resolve_runtime_config(args)
    cluster_and_save_trajectories(output_dir=output_dir, config=config, overwrite=args.overwrite)
    return 0
