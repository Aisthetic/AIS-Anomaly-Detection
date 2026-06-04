from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import SEQUENCE_FEATURES, configure_logging, ensure_directory, write_json

LOGGER = logging.getLogger(__name__)


def compute_minmax_stats(frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for column in feature_columns:
        min_value = float(frame[column].min())
        max_value = float(frame[column].max())
        stats[column] = {"min": min_value, "max": max_value}
    return stats


def normalize_features(values: np.ndarray, stats: dict[str, dict[str, float]], feature_columns: list[str]) -> np.ndarray:
    normalized = values.astype(np.float32).copy()
    for index, column in enumerate(feature_columns):
        min_value = stats[column]["min"]
        max_value = stats[column]["max"]
        scale = max_value - min_value
        if scale == 0:
            normalized[:, index] = 0.0
        else:
            normalized[:, index] = (normalized[:, index] - min_value) / scale
    return normalized


def build_transformer_samples(
    frame: pd.DataFrame,
    stats: dict[str, dict[str, float]],
    sequence_length: int,
    feature_columns: list[str],
) -> dict[str, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    trajectory_ids: list[str] = []
    mmsi_values: list[int] = []
    target_times: list[str] = []

    for trajectory_id, group in frame.groupby("trajectory_id", sort=False):
        ordered = group.sort_values("BaseDateTime", kind="stable")
        raw_values = ordered[feature_columns].to_numpy(dtype=np.float32)
        normalized_values = normalize_features(raw_values, stats=stats, feature_columns=feature_columns)
        if normalized_values.shape[0] <= sequence_length:
            continue

        sample_count = normalized_values.shape[0] - sequence_length
        x_array = np.stack(
            [normalized_values[index : index + sequence_length] for index in range(sample_count)],
            axis=0,
        ).astype(np.float32)
        y_array = np.stack(
            [normalized_values[index + sequence_length] for index in range(sample_count)],
            axis=0,
        ).astype(np.float32)

        x_parts.append(x_array)
        y_parts.append(y_array)
        target_rows = ordered.iloc[sequence_length:]
        trajectory_ids.extend([str(trajectory_id)] * sample_count)
        mmsi_values.extend(int(value) for value in target_rows["MMSI"].tolist())
        target_times.extend(target_rows["BaseDateTime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist())

    if x_parts:
        x = np.concatenate(x_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
    else:
        x = np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32)
        y = np.empty((0, len(feature_columns)), dtype=np.float32)

    return {
        "X": x,
        "y": y,
        "trajectory_id": np.asarray(trajectory_ids, dtype=str),
        "MMSI": np.asarray(mmsi_values, dtype=np.int64),
        "target_time": np.asarray(target_times, dtype=str),
    }


def save_npz_bundle(path: Path, payload: dict[str, np.ndarray]) -> None:
    ensure_directory(path.parent)
    np.savez_compressed(path, **payload)


def build_sequence_datasets(
    processed_dir: Path,
    sequence_length: int,
    feature_columns: list[str] | None = None,
) -> dict[str, Path]:
    feature_columns = feature_columns or SEQUENCE_FEATURES
    train_path = processed_dir / "train_trajectories.parquet"
    test_path = processed_dir / "test_trajectories.parquet"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Train/test trajectory Parquet files are required before building sequences.")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    stats = compute_minmax_stats(train_df, feature_columns=feature_columns)
    stats_path = processed_dir / "normalization_stats.json"
    stats_payload: dict[str, Any] = {
        "sequence_length": sequence_length,
        "feature_columns": feature_columns,
        "stats": stats,
    }
    write_json(stats_path, stats_payload)

    train_samples = build_transformer_samples(
        frame=train_df,
        stats=stats,
        sequence_length=sequence_length,
        feature_columns=feature_columns,
    )
    test_samples = build_transformer_samples(
        frame=test_df,
        stats=stats,
        sequence_length=sequence_length,
        feature_columns=feature_columns,
    )

    train_npz_path = processed_dir / "transformer_train.npz"
    test_npz_path = processed_dir / "transformer_test.npz"
    save_npz_bundle(train_npz_path, train_samples)
    save_npz_bundle(test_npz_path, test_samples)

    LOGGER.info("Saved Transformer sequences to %s and %s", train_npz_path, test_npz_path)
    return {
        "stats_path": stats_path,
        "train_npz_path": train_npz_path,
        "test_npz_path": test_npz_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build supervised Transformer sequence datasets.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Directory containing processed trajectories.")
    parser.add_argument("--sequence-length", type=int, help="Input sequence length.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    sequence_length = args.sequence_length or (config.processing.sequence_length if config else 10)
    build_sequence_datasets(processed_dir=processed_dir, sequence_length=sequence_length)
    return 0
