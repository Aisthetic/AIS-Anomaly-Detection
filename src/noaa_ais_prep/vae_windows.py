from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PipelineConfig, VaeMethodConfig, load_pipeline_config
from noaa_ais_prep.utils import configure_logging, ensure_directory, write_json
from noaa_ais_prep.vae_common import (
    VAE_FEATURES,
    add_vae_features,
    compute_vae_feature_stats,
    get_vae_output_paths,
    normalize_vae_values,
    validate_vae_config,
)

LOGGER = logging.getLogger(__name__)


def split_existing_train_into_train_val(
    train_frame: pd.DataFrame,
    validation_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_mmsi = np.array(sorted(int(value) for value in train_frame["MMSI"].dropna().unique()))
    if unique_mmsi.size == 0:
        raise ValueError("Cannot build VAE windows from an empty train split.")
    rng = np.random.default_rng(random_seed + 17)
    shuffled = unique_mmsi.copy()
    rng.shuffle(shuffled)
    if shuffled.size == 1:
        val_size = 0
    else:
        val_size = int(np.floor(shuffled.size * validation_fraction))
        val_size = min(max(val_size, 1), shuffled.size - 1)
    val_mmsi = set(int(value) for value in shuffled[:val_size])
    train_mmsi = set(int(value) for value in shuffled[val_size:])
    split = pd.DataFrame(
        {
            "MMSI": unique_mmsi.astype(int),
            "split": ["val" if int(value) in val_mmsi else "train" for value in unique_mmsi],
        }
    )
    train_df = train_frame.loc[train_frame["MMSI"].isin(train_mmsi)].copy().reset_index(drop=True)
    val_df = train_frame.loc[train_frame["MMSI"].isin(val_mmsi)].copy().reset_index(drop=True)
    return train_df, val_df, split


def valid_window_starts(times: pd.Series, window_size: int, stride: int) -> list[int]:
    if len(times) < window_size:
        return []
    ordered = pd.to_datetime(times, utc=True)
    diffs = ordered.diff().dt.total_seconds().to_numpy(dtype=float)
    bad_diffs = np.abs(diffs[1:] - 60.0) > 1e-6
    bad_prefix = np.concatenate([[0], np.cumsum(bad_diffs)])
    starts: list[int] = []
    for start in range(0, len(times) - window_size + 1, stride):
        end = start + window_size - 1
        if bad_prefix[end] - bad_prefix[start] == 0:
            starts.append(start)
    return starts


def count_windows(frame: pd.DataFrame, window_size: int, stride: int) -> int:
    total = 0
    for _, group in frame.groupby("trajectory_id", sort=False):
        total += len(valid_window_starts(group.sort_values("BaseDateTime", kind="stable")["BaseDateTime"], window_size, stride))
    return int(total)


def _first_or_default(values: pd.Series, default: Any) -> Any:
    non_null = values.dropna()
    return non_null.iloc[0] if not non_null.empty else default


def anomaly_window_label(window_size: int, anomaly_point_count: int, min_fraction: float) -> bool:
    required_points = max(1, int(np.ceil(float(window_size) * float(min_fraction))))
    return int(anomaly_point_count) >= required_points


def write_window_array_and_index(
    frame: pd.DataFrame,
    bbox: BBox,
    stats: dict[str, dict[str, float]],
    config: VaeMethodConfig,
    array_path: Path,
    index_path: Path,
    source_split: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    if array_path.exists() and index_path.exists() and not overwrite:
        return {"array_path": array_path, "index_path": index_path, "window_count": int(pd.read_parquet(index_path).shape[0])}

    ensure_directory(array_path.parent)
    window_size = int(config.window_length_minutes)
    stride = int(config.window_stride_minutes)
    enriched = add_vae_features(frame, bbox=bbox).sort_values(["trajectory_id", "BaseDateTime"], kind="stable")
    window_count = count_windows(enriched, window_size=window_size, stride=stride)
    windows = np.lib.format.open_memmap(
        array_path,
        mode="w+",
        dtype=np.float32,
        shape=(window_count, window_size, len(config.feature_columns)),
    )

    rows: list[dict[str, Any]] = []
    write_index = 0
    for trajectory_id, group in enriched.groupby("trajectory_id", sort=False):
        ordered = group.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
        starts = valid_window_starts(ordered["BaseDateTime"], window_size=window_size, stride=stride)
        if not starts:
            continue
        values = ordered[config.feature_columns].to_numpy(dtype=np.float32)
        normalized = normalize_vae_values(values, stats=stats, feature_columns=config.feature_columns)
        for start in starts:
            end = start + window_size - 1
            windows[write_index] = normalized[start : end + 1]
            window_rows = ordered.iloc[start : end + 1]
            if "is_injected_anomaly" in window_rows.columns:
                anomaly_mask = window_rows["is_injected_anomaly"].fillna(False).astype(bool)
                anomaly_point_count = int(anomaly_mask.sum())
                anomaly_fraction = anomaly_point_count / max(window_size, 1)
                is_anomaly = anomaly_window_label(
                    window_size=window_size,
                    anomaly_point_count=anomaly_point_count,
                    min_fraction=config.synthetic_window_label_min_fraction,
                )
                scenario_type = str(_first_or_default(window_rows.get("scenario_type", pd.Series(dtype=object)), "clean"))
                anomaly_start_time = _first_or_default(window_rows.get("anomaly_start_time", pd.Series(dtype=object)), pd.NaT)
                anomaly_end_time = _first_or_default(window_rows.get("anomaly_end_time", pd.Series(dtype=object)), pd.NaT)
            else:
                is_anomaly = False
                anomaly_point_count = 0
                anomaly_fraction = 0.0
                scenario_type = "clean"
                anomaly_start_time = pd.NaT
                anomaly_end_time = pd.NaT
            rows.append(
                {
                    "window_id": f"{source_split}_{write_index}",
                    "window_index": write_index,
                    "trajectory_id": str(trajectory_id),
                    "MMSI": int(ordered.at[start, "MMSI"]),
                    "window_start_time": pd.Timestamp(ordered.at[start, "BaseDateTime"]),
                    "window_end_time": pd.Timestamp(ordered.at[end, "BaseDateTime"]),
                    "vessel_type_group": str(ordered.at[start, "vessel_type_group"]),
                    "source_split": source_split,
                    "is_anomaly_window": is_anomaly,
                    "anomaly_point_count": anomaly_point_count,
                    "anomaly_coverage_fraction": anomaly_fraction,
                    "scenario_type": scenario_type,
                    "anomaly_start_time": anomaly_start_time,
                    "anomaly_end_time": anomaly_end_time,
                }
            )
            write_index += 1
    windows.flush()
    index = pd.DataFrame(rows)
    index.to_parquet(index_path, index=False)
    return {"array_path": array_path, "index_path": index_path, "window_count": int(window_count)}


def build_vae_windows(
    processed_dir: Path,
    output_dir: Path,
    bbox: BBox,
    config: VaeMethodConfig,
    overwrite: bool = False,
) -> dict[str, Path]:
    validate_vae_config(config)
    paths = get_vae_output_paths(output_dir)
    expected_paths = [
        paths["train_windows_path"],
        paths["val_windows_path"],
        paths["test_windows_path"],
        paths["train_index_path"],
        paths["val_index_path"],
        paths["test_index_path"],
        paths["split_path"],
        paths["normalization_stats_path"],
    ]
    if all(path.exists() for path in expected_paths) and not overwrite:
        LOGGER.info("Using existing VAE windows in %s", output_dir)
        return {key: paths[key] for key in paths if key.endswith("_path") and paths[key].exists()}

    train_path = processed_dir / "train_trajectories.parquet"
    test_path = processed_dir / "test_trajectories.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("VAE windows require train_trajectories.parquet and test_trajectories.parquet.")

    train_full = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    train_df, val_df, split_df = split_existing_train_into_train_val(
        train_frame=train_full,
        validation_fraction=config.validation_fraction,
        random_seed=config.random_seed,
    )
    test_split = pd.DataFrame(
        {
            "MMSI": sorted(int(value) for value in test_df["MMSI"].dropna().unique()),
            "split": "test",
        }
    )
    split_df = pd.concat([split_df, test_split], ignore_index=True).sort_values(["split", "MMSI"], kind="stable")

    train_features = add_vae_features(train_df, bbox=bbox)
    stats = compute_vae_feature_stats(train_features)
    stats_payload = {
        "window_length_minutes": int(config.window_length_minutes),
        "window_stride_minutes": int(config.window_stride_minutes),
        "feature_columns": config.feature_columns,
        "stats": stats,
        "train_rows": int(train_df.shape[0]),
        "val_rows": int(val_df.shape[0]),
        "test_rows": int(test_df.shape[0]),
        "train_mmsi": int(train_df["MMSI"].nunique()),
        "val_mmsi": int(val_df["MMSI"].nunique()),
        "test_mmsi": int(test_df["MMSI"].nunique()),
    }

    write_window_array_and_index(
        frame=train_df,
        bbox=bbox,
        stats=stats,
        config=config,
        array_path=paths["train_windows_path"],
        index_path=paths["train_index_path"],
        source_split="train",
        overwrite=overwrite,
    )
    write_window_array_and_index(
        frame=val_df,
        bbox=bbox,
        stats=stats,
        config=config,
        array_path=paths["val_windows_path"],
        index_path=paths["val_index_path"],
        source_split="val",
        overwrite=overwrite,
    )
    write_window_array_and_index(
        frame=test_df,
        bbox=bbox,
        stats=stats,
        config=config,
        array_path=paths["test_windows_path"],
        index_path=paths["test_index_path"],
        source_split="test",
        overwrite=overwrite,
    )
    split_df.to_csv(paths["split_path"], index=False)
    write_json(paths["normalization_stats_path"], stats_payload)
    LOGGER.info("Built VAE windows in %s", output_dir)
    return {
        "train_windows_path": paths["train_windows_path"],
        "val_windows_path": paths["val_windows_path"],
        "test_windows_path": paths["test_windows_path"],
        "normalization_stats_path": paths["normalization_stats_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build beta-VAE trajectory windows.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Processed data directory.")
    parser.add_argument("--output-dir", type=Path, help="VAE output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild windows even if outputs exist.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, Path, BBox, VaeMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    vae_config = config.vae_method if config else VaeMethodConfig()
    output_dir = args.output_dir or vae_config.output_dir
    if output_dir != vae_config.output_dir:
        vae_config = VaeMethodConfig(**{**vae_config.__dict__, "output_dir": output_dir})
    bbox = config.bbox if config else BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    return processed_dir, output_dir, bbox, vae_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    processed_dir, output_dir, bbox, config = _resolve_runtime_config(args)
    build_vae_windows(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        overwrite=args.overwrite,
    )
    return 0
