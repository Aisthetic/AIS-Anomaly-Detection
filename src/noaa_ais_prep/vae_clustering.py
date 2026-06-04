from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import PipelineConfig, VaeMethodConfig, load_pipeline_config
from noaa_ais_prep.paper_common import cluster_label_stats
from noaa_ais_prep.utils import configure_logging, write_json
from noaa_ais_prep.vae_common import get_vae_output_paths, validate_vae_config
from noaa_ais_prep.vae_detection import encode_windows

LOGGER = logging.getLogger(__name__)


def _fallback_density_labels(embeddings: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    n_rows = embeddings.shape[0]
    labels = np.full(n_rows, -1, dtype=int)
    if n_rows < min_cluster_size:
        return labels
    distances = np.sqrt(((embeddings[:, None, :] - embeddings[None, :, :]) ** 2).sum(axis=2))
    kth = min(max(min_samples, 1), n_rows - 1)
    nearest = np.sort(distances, axis=1)[:, kth]
    eps = float(np.quantile(nearest, 0.75))
    visited = np.zeros(n_rows, dtype=bool)
    cluster_id = 0
    for start in range(n_rows):
        if visited[start]:
            continue
        neighbors = np.where(distances[start] <= eps)[0].tolist()
        if len(neighbors) < min_samples:
            visited[start] = True
            continue
        component: list[int] = []
        queue = neighbors
        while queue:
            idx = queue.pop()
            if visited[idx]:
                continue
            visited[idx] = True
            component.append(idx)
            idx_neighbors = np.where(distances[idx] <= eps)[0].tolist()
            if len(idx_neighbors) >= min_samples:
                queue.extend(idx_neighbors)
        if len(component) >= min_cluster_size:
            labels[component] = cluster_id
            cluster_id += 1
    return labels


def cluster_latent_embeddings(
    embeddings: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
) -> np.ndarray:
    if embeddings.shape[0] == 0:
        return np.empty((0,), dtype=int)
    try:
        from sklearn.cluster import HDBSCAN

        clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
        return clusterer.fit_predict(embeddings).astype(int)
    except Exception:
        return _fallback_density_labels(
            embeddings=embeddings,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
        )


def encode_clean_windows(
    output_dir: Path,
    config: VaeMethodConfig,
    device_name: str = "auto",
) -> pd.DataFrame:
    paths = get_vae_output_paths(output_dir)
    frames: list[pd.DataFrame] = []
    for split_name, array_key, index_key in [
        ("train", "train_windows_path", "train_index_path"),
        ("val", "val_windows_path", "val_index_path"),
        ("test", "test_windows_path", "test_index_path"),
    ]:
        mu = encode_windows(
            output_dir=output_dir,
            config=config,
            array_path=paths[array_key],
            device_name=device_name,
        )
        index = pd.read_parquet(paths[index_key]).reset_index(drop=True)
        latent = pd.DataFrame(mu, columns=[f"z_{idx}" for idx in range(mu.shape[1])])
        index["source_split"] = split_name
        frames.append(pd.concat([index, latent], axis=1))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_trajectory_embeddings(window_embeddings: pd.DataFrame) -> pd.DataFrame:
    latent_columns = [column for column in window_embeddings.columns if column.startswith("z_")]
    grouped = (
        window_embeddings.groupby(["trajectory_id", "MMSI"], sort=False)
        .agg(
            {**{column: "median" for column in latent_columns}, "vessel_type_group": "first", "source_split": "first"}
        )
        .reset_index()
    )
    return grouped


def cluster_vae_latent(
    output_dir: Path,
    config: VaeMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, Path]:
    validate_vae_config(config)
    paths = get_vae_output_paths(output_dir)
    if (
        paths["window_latent_embeddings_path"].exists()
        and paths["trajectory_latent_embeddings_path"].exists()
        and paths["clusters_path"].exists()
        and paths["cluster_summary_path"].exists()
        and not overwrite
    ):
        LOGGER.info("Using existing VAE latent clustering artifacts in %s", output_dir)
        return {
            "clusters_path": paths["clusters_path"],
            "cluster_summary_path": paths["cluster_summary_path"],
        }

    window_embeddings = encode_clean_windows(output_dir=output_dir, config=config, device_name=device_name)
    trajectory_embeddings = aggregate_trajectory_embeddings(window_embeddings)
    latent_columns = [column for column in trajectory_embeddings.columns if column.startswith("z_")]
    labels = cluster_latent_embeddings(
        trajectory_embeddings[latent_columns].to_numpy(dtype=np.float32),
        min_cluster_size=config.cluster_min_cluster_size,
        min_samples=config.cluster_min_samples,
    )
    clusters = trajectory_embeddings[["trajectory_id", "MMSI", "vessel_type_group", "source_split"]].copy()
    clusters["raw_cluster_label"] = labels
    clusters["cluster_id"] = [
        f"vae:{label}" if int(label) >= 0 else None
        for label in labels
    ]
    clusters["is_noise"] = clusters["cluster_id"].isna()
    cluster_sizes = clusters.loc[~clusters["is_noise"], "cluster_id"].value_counts().to_dict()
    clusters["cluster_size"] = clusters["cluster_id"].map(cluster_sizes).fillna(0).astype(int)
    summary: dict[str, Any] = {
        **cluster_label_stats(clusters),
        "num_trajectories": int(clusters.shape[0]),
        "num_unique_mmsi": int(clusters["MMSI"].nunique()) if not clusters.empty else 0,
        "latent_dim": len(latent_columns),
        "cluster_min_cluster_size": int(config.cluster_min_cluster_size),
        "cluster_min_samples": int(config.cluster_min_samples),
    }

    window_embeddings.to_parquet(paths["window_latent_embeddings_path"], index=False)
    trajectory_embeddings.to_parquet(paths["trajectory_latent_embeddings_path"], index=False)
    clusters.to_parquet(paths["clusters_path"], index=False)
    write_json(paths["cluster_summary_path"], summary)
    LOGGER.info("Saved VAE latent clusters to %s", paths["clusters_path"])
    return {
        "window_latent_embeddings_path": paths["window_latent_embeddings_path"],
        "trajectory_latent_embeddings_path": paths["trajectory_latent_embeddings_path"],
        "clusters_path": paths["clusters_path"],
        "cluster_summary_path": paths["cluster_summary_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cluster beta-VAE trajectory latent embeddings.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="VAE output directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute latent clustering outputs.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, VaeMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    vae_config = config.vae_method if config else VaeMethodConfig()
    output_dir = args.output_dir or vae_config.output_dir
    if output_dir != vae_config.output_dir:
        vae_config = VaeMethodConfig(**{**vae_config.__dict__, "output_dir": output_dir})
    return output_dir, vae_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    output_dir, config = _resolve_runtime_config(args)
    cluster_vae_latent(
        output_dir=output_dir,
        config=config,
        device_name=args.device,
        overwrite=args.overwrite,
    )
    return 0
