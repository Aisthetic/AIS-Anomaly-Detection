from __future__ import annotations

import argparse
import logging
import math
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_common import compute_feature_stats, get_paper_output_paths
from noaa_ais_prep.paper_method import add_projected_coordinates
from noaa_ais_prep.utils import circular_abs_diff_degrees, configure_logging, ensure_directory, write_json

LOGGER = logging.getLogger(__name__)

_SEQUENCE_LOOKUP: dict[str, np.ndarray] = {}


def _init_dtw_worker(sequence_lookup: dict[str, np.ndarray]) -> None:
    global _SEQUENCE_LOOKUP
    _SEQUENCE_LOOKUP = sequence_lookup


def _point_distance(left: np.ndarray, right: np.ndarray) -> float:
    cog_distance = circular_abs_diff_degrees(float(left[3]), float(right[3])) / 180.0
    diff = left[:3] - right[:3]
    return float(math.sqrt(float(np.dot(diff, diff)) + cog_distance * cog_distance))


def dtw_distance(left: np.ndarray, right: np.ndarray, window: int | None = None) -> float:
    left_size = left.shape[0]
    right_size = right.shape[0]
    if left_size == 0 or right_size == 0:
        return float("inf")

    if window is None:
        window = max(left_size, right_size)
    window = max(window, abs(left_size - right_size))

    cost = np.full((left_size + 1, right_size + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0
    for i in range(1, left_size + 1):
        j_start = max(1, i - window)
        j_end = min(right_size, i + window) + 1
        for j in range(j_start, j_end):
            point_cost = _point_distance(left[i - 1], right[j - 1])
            cost[i, j] = point_cost + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[left_size, right_size])


def _compute_pair_distance(pair: tuple[str, str, int | None]) -> tuple[str, str, float]:
    left_id, right_id, window = pair
    return left_id, right_id, dtw_distance(_SEQUENCE_LOOKUP[left_id], _SEQUENCE_LOOKUP[right_id], window=window)


def build_normalized_sequence_lookup(
    compressed: pd.DataFrame,
    feature_columns: list[str],
    bbox: BBox,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    projected = compressed
    if "x_m" not in projected.columns or "y_m" not in projected.columns:
        projected = add_projected_coordinates(compressed, bbox=bbox)

    base_stats = compute_feature_stats(projected, [column for column in feature_columns if column != "COG"])
    lookup: dict[str, np.ndarray] = {}

    for trajectory_id, group in projected.groupby("trajectory_id", sort=False):
        ordered = group.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
        values = np.empty((len(ordered), len(feature_columns)), dtype=np.float64)
        for index, column in enumerate(feature_columns):
            if column == "COG":
                values[:, index] = ordered[column].to_numpy(dtype=float)
            else:
                min_value = base_stats[column]["min"]
                max_value = base_stats[column]["max"]
                scale = max_value - min_value
                raw = ordered[column].to_numpy(dtype=float)
                values[:, index] = 0.0 if scale == 0 else (raw - min_value) / scale
        lookup[str(trajectory_id)] = values

    stats = {**base_stats, "COG": {"min": 0.0, "max": 360.0}}
    return lookup, stats


def compute_dtw_distance_table(
    compressed: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    config: PaperMethodConfig,
    bbox: BBox,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if candidate_pairs.empty:
        empty = pd.DataFrame(columns=["trajectory_id_left", "trajectory_id_right", "trajectory_type_group", "dtw_distance"])
        return empty, {
            "num_unique_pairs": 0,
            "num_sparse_rows": 0,
            "feature_stats": {},
            "dtw_distance_summary": {},
            "workers_used": 0,
        }

    feature_columns = config.dtw_feature_columns
    sequence_lookup, feature_stats = build_normalized_sequence_lookup(compressed, feature_columns=feature_columns, bbox=bbox)
    pair_specs = [
        (str(row.trajectory_id_left), str(row.trajectory_id_right), config.dtw_window)
        for row in candidate_pairs.itertuples(index=False)
    ]

    workers = config.dtw_workers if config.dtw_workers is not None else os.cpu_count() or 1
    workers = max(int(workers), 1)
    if workers == 1:
        _init_dtw_worker(sequence_lookup)
        pair_results = [_compute_pair_distance(spec) for spec in pair_specs]
    else:
        with Pool(processes=workers, initializer=_init_dtw_worker, initargs=(sequence_lookup,)) as pool:
            pair_results = list(pool.imap(_compute_pair_distance, pair_specs, chunksize=256))

    pair_distance_df = pd.DataFrame(pair_results, columns=["trajectory_id_left", "trajectory_id_right", "dtw_distance"])
    merged = candidate_pairs.merge(
        pair_distance_df,
        on=["trajectory_id_left", "trajectory_id_right"],
        how="left",
        validate="one_to_one",
    )
    swapped = merged.rename(
        columns={
            "trajectory_id_left": "trajectory_id_right",
            "trajectory_id_right": "trajectory_id_left",
        }
    )
    sparse = pd.concat([merged, swapped], ignore_index=True)
    sparse = sparse.sort_values(
        ["trajectory_type_group", "trajectory_id_left", "trajectory_id_right"],
        kind="stable",
    ).reset_index(drop=True)

    summary = {
        "num_unique_pairs": int(merged.shape[0]),
        "num_sparse_rows": int(sparse.shape[0]),
        "workers_used": workers,
        "feature_columns": feature_columns,
        "feature_stats": feature_stats,
        "dtw_distance_summary": merged["dtw_distance"].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]).to_dict(),
    }
    return sparse, summary


def compute_and_save_dtw_distances(
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    overwrite: bool = False,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if paths["dtw_distances_path"].exists() and paths["dtw_stats_path"].exists() and not overwrite:
        LOGGER.info("Using existing DTW outputs in %s", output_dir)
        return {
            "dtw_distances_path": paths["dtw_distances_path"],
            "dtw_stats_path": paths["dtw_stats_path"],
        }

    compressed = pd.read_parquet(paths["compressed_path"])
    candidate_pairs = pd.read_parquet(paths["candidate_pairs_path"])
    sparse, summary = compute_dtw_distance_table(compressed=compressed, candidate_pairs=candidate_pairs, config=config, bbox=bbox)

    ensure_directory(output_dir)
    sparse.to_parquet(paths["dtw_distances_path"], index=False)
    write_json(paths["dtw_stats_path"], summary)
    LOGGER.info("Saved DTW distance table to %s", paths["dtw_distances_path"])
    return {
        "dtw_distances_path": paths["dtw_distances_path"],
        "dtw_stats_path": paths["dtw_stats_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute sparse DTW distances for paper-method candidate trajectory pairs.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="Paper-method output directory.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute DTW distances even if outputs exist.")
    parser.add_argument("--dtw-workers", type=int, help="Override DTW worker count.")
    parser.add_argument("--dtw-window", type=int, help="Override DTW Sakoe-Chiba window size.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, BBox, PaperMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    paper_config = PaperMethodConfig(
        **{
            **paper_config.__dict__,
            "output_dir": output_dir,
            "dtw_workers": args.dtw_workers if args.dtw_workers is not None else paper_config.dtw_workers,
            "dtw_window": args.dtw_window if args.dtw_window is not None else paper_config.dtw_window,
        }
    )
    bbox = config.bbox if config else BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    return output_dir, bbox, paper_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    output_dir, bbox, config = _resolve_runtime_config(args)
    compute_and_save_dtw_distances(output_dir=output_dir, bbox=bbox, config=config, overwrite=args.overwrite)
    return 0
