from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_common import PAPER_SEQUENCE_FEATURES, build_sequence_samples, compute_feature_stats, get_paper_output_paths
from noaa_ais_prep.splitting import split_by_mmsi_train_val_test
from noaa_ais_prep.utils import configure_logging, ensure_directory, write_json

LOGGER = logging.getLogger(__name__)


def save_npz_bundle(path: Path, payload: dict[str, np.ndarray]) -> None:
    ensure_directory(path.parent)
    np.savez_compressed(path, **payload)


def extract_normal_trajectory_corpus(
    processed_dir: Path,
    output_dir: Path,
    train_fraction: float,
    sequence_length: int,
    validation_fraction: float,
    random_seed: int,
    overwrite: bool = False,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if (
        paths["normal_trajectories_path"].exists()
        and paths["normal_train_path"].exists()
        and paths["normal_val_path"].exists()
        and paths["normal_test_path"].exists()
        and paths["normal_split_path"].exists()
        and paths["normalization_stats_path"].exists()
        and paths["train_npz_path"].exists()
        and paths["test_npz_path"].exists()
        and not overwrite
    ):
        LOGGER.info("Using existing normal-only paper sequence artifacts in %s", output_dir)
        return {
            "normal_trajectories_path": paths["normal_trajectories_path"],
            "normal_train_path": paths["normal_train_path"],
            "normal_val_path": paths["normal_val_path"],
            "normal_test_path": paths["normal_test_path"],
            "normal_split_path": paths["normal_split_path"],
            "normalization_stats_path": paths["normalization_stats_path"],
            "train_npz_path": paths["train_npz_path"],
            "test_npz_path": paths["test_npz_path"],
        }

    trajectories_path = processed_dir / "trajectories_clean.parquet"
    if not trajectories_path.exists():
        raise FileNotFoundError(f"Processed trajectories not found: {trajectories_path}")

    clusters = pd.read_parquet(paths["clusters_path"])
    normal_ids = set(clusters.loc[~clusters["is_noise"], "trajectory_id"].astype(str))
    trajectories = pd.read_parquet(trajectories_path)
    normal_trajectories = trajectories.loc[trajectories["trajectory_id"].astype(str).isin(normal_ids)].copy()
    if normal_trajectories.empty:
        raise ValueError("No normal trajectories remained after clustering.")

    train_df, val_df, test_df, split_df = split_by_mmsi_train_val_test(
        frame=normal_trajectories,
        train_fraction=train_fraction,
        validation_fraction_of_train=validation_fraction,
        random_seed=random_seed,
    )

    stats = compute_feature_stats(train_df, PAPER_SEQUENCE_FEATURES)
    stats_payload: dict[str, Any] = {
        "sequence_length": sequence_length,
        "feature_columns": PAPER_SEQUENCE_FEATURES,
        "stats": stats,
        "train_rows": int(train_df.shape[0]),
        "val_rows": int(val_df.shape[0]),
        "test_rows": int(test_df.shape[0]),
        "train_mmsi": int(train_df["MMSI"].nunique()),
        "val_mmsi": int(val_df["MMSI"].nunique()),
        "test_mmsi": int(test_df["MMSI"].nunique()),
    }

    train_samples = build_sequence_samples(train_df, stats=stats, sequence_length=sequence_length)
    test_samples = build_sequence_samples(test_df, stats=stats, sequence_length=sequence_length)

    ensure_directory(output_dir)
    normal_trajectories.to_parquet(paths["normal_trajectories_path"], index=False)
    train_df.to_parquet(paths["normal_train_path"], index=False)
    val_df.to_parquet(paths["normal_val_path"], index=False)
    test_df.to_parquet(paths["normal_test_path"], index=False)
    split_df.to_csv(paths["normal_split_path"], index=False)
    write_json(paths["normalization_stats_path"], stats_payload)
    save_npz_bundle(paths["train_npz_path"], train_samples)
    save_npz_bundle(paths["test_npz_path"], test_samples)

    LOGGER.info("Saved normal-only paper sequence artifacts to %s", output_dir)
    return {
        "normal_trajectories_path": paths["normal_trajectories_path"],
        "normal_train_path": paths["normal_train_path"],
        "normal_val_path": paths["normal_val_path"],
        "normal_test_path": paths["normal_test_path"],
        "normal_split_path": paths["normal_split_path"],
        "normalization_stats_path": paths["normalization_stats_path"],
        "train_npz_path": paths["train_npz_path"],
        "test_npz_path": paths["test_npz_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build normal-only paper-method train/val/test sequence artifacts.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Base processed directory containing trajectories_clean.parquet.")
    parser.add_argument("--output-dir", type=Path, help="Paper-method output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild normal-only sequence artifacts.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, Path, int, float, float]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    sequence_length = config.processing.sequence_length if config else 10
    train_fraction = config.processing.train_fraction if config else 0.8
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    validation_fraction = paper_config.transformer_validation_fraction
    random_seed = paper_config.normal_only_split_seed
    return processed_dir, output_dir, sequence_length, train_fraction, validation_fraction, random_seed


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    processed_dir, output_dir, sequence_length, train_fraction, validation_fraction, random_seed = _resolve_runtime_config(args)
    extract_normal_trajectory_corpus(
        processed_dir=processed_dir,
        output_dir=output_dir,
        train_fraction=train_fraction,
        sequence_length=sequence_length,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        overwrite=args.overwrite,
    )
    return 0
