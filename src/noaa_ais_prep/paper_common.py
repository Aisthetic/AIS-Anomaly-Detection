from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PaperMethodConfig
from noaa_ais_prep.paper_method import project_lon_lat_to_local_xy
from noaa_ais_prep.utils import SEQUENCE_FEATURES, circular_abs_diff_degrees, ensure_directory, minmax_normalize

PAPER_SEQUENCE_FEATURES = SEQUENCE_FEATURES
SCENARIO_TYPES = [
    "lateral_offset",
    "course_shift",
    "acceleration",
    "deceleration",
]


def get_paper_output_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "compressed_path": output_dir / "trajectories_mdl.parquet",
        "summaries_path": output_dir / "trajectory_summaries.parquet",
        "candidate_pairs_path": output_dir / "dtw_candidate_pairs.parquet",
        "stage1_summary_json_path": output_dir / "paper_method_stage1_summary.json",
        "dtw_distances_path": output_dir / "dtw_distances.parquet",
        "dtw_stats_path": output_dir / "dtw_distance_stats.json",
        "clusters_path": output_dir / "trajectory_clusters.parquet",
        "cluster_summary_path": output_dir / "cluster_summary.json",
        "normal_trajectories_path": output_dir / "normal_trajectories.parquet",
        "normal_train_path": output_dir / "normal_train_trajectories.parquet",
        "normal_val_path": output_dir / "normal_val_trajectories.parquet",
        "normal_test_path": output_dir / "normal_test_trajectories.parquet",
        "normal_split_path": output_dir / "normal_split_mmsi.csv",
        "normalization_stats_path": output_dir / "normalization_stats.json",
        "train_npz_path": output_dir / "transformer_train.npz",
        "test_npz_path": output_dir / "transformer_test.npz",
        "best_model_path": output_dir / "best_model.pt",
        "training_history_path": output_dir / "training_history.json",
        "calibrated_thresholds_path": output_dir / "calibrated_thresholds.json",
        "synthetic_anomalies_path": output_dir / "synthetic_anomalies.parquet",
        "synthetic_detection_path": output_dir / "synthetic_detection_results.parquet",
        "synthetic_evaluation_path": output_dir / "synthetic_evaluation.json",
        "real_scores_path": output_dir / "real_anomaly_scores.parquet",
        "manual_review_path": output_dir / "manual_review_candidates.parquet",
        "report_path": output_dir / "paper_method_report.md",
        "run_manifest_path": output_dir / "run_manifest.json",
        "tuning_run_report_path": output_dir / "tuning_run_report.md",
    }


def load_stage1_artifacts(output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = get_paper_output_paths(output_dir)
    return (
        pd.read_parquet(paths["compressed_path"]),
        pd.read_parquet(paths["summaries_path"]),
        pd.read_parquet(paths["candidate_pairs_path"]),
    )


def compute_feature_stats(frame: pd.DataFrame, feature_columns: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for column in feature_columns:
        stats[column] = {
            "min": float(frame[column].min()),
            "max": float(frame[column].max()),
        }
    return stats


def normalize_feature_frame(
    frame: pd.DataFrame,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str],
) -> pd.DataFrame:
    normalized = frame.copy()
    for column in feature_columns:
        normalized[column] = minmax_normalize(
            normalized[column].to_numpy(dtype=float),
            min_value=stats[column]["min"],
            max_value=stats[column]["max"],
        )
    return normalized


def normalize_sequence_values(
    values: np.ndarray,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str],
) -> np.ndarray:
    normalized = values.astype(np.float32).copy()
    for index, column in enumerate(feature_columns):
        normalized[:, index] = minmax_normalize(
            normalized[:, index].astype(float),
            min_value=stats[column]["min"],
            max_value=stats[column]["max"],
        )
    return normalized.astype(np.float32)


def denormalize_vector(
    values: np.ndarray,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str],
) -> np.ndarray:
    restored = values.astype(np.float64).copy()
    for index, column in enumerate(feature_columns):
        min_value = stats[column]["min"]
        max_value = stats[column]["max"]
        scale = max_value - min_value
        if scale == 0:
            restored[:, index] = min_value
        else:
            restored[:, index] = restored[:, index] * scale + min_value
    return restored


def point_distance_components(
    actual_lon: np.ndarray,
    actual_lat: np.ndarray,
    predicted_lon: np.ndarray,
    predicted_lat: np.ndarray,
    bbox: BBox,
) -> np.ndarray:
    reference_lon = (bbox.min_lon + bbox.max_lon) / 2.0
    reference_lat = (bbox.min_lat + bbox.max_lat) / 2.0
    actual_x, actual_y = project_lon_lat_to_local_xy(actual_lon, actual_lat, reference_lon, reference_lat)
    pred_x, pred_y = project_lon_lat_to_local_xy(predicted_lon, predicted_lat, reference_lon, reference_lat)
    return np.sqrt((actual_x - pred_x) ** 2 + (actual_y - pred_y) ** 2)


def score_prediction_rows(
    frame: pd.DataFrame,
    bbox: BBox,
    config: PaperMethodConfig,
    threshold_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    threshold_values = threshold_values or {}
    position_warning_m = float(threshold_values.get("position_warning_m", config.position_warning_m))
    position_alert_m = float(threshold_values.get("position_alert_m", config.position_alert_m))
    speed_error_fraction = float(threshold_values.get("speed_error_fraction", config.speed_error_fraction))
    speed_error_floor_knots = float(threshold_values.get("speed_error_floor_knots", config.speed_error_floor_knots))
    course_error_threshold_deg = float(
        threshold_values.get("course_error_threshold_deg", config.course_error_threshold_deg)
    )

    scored = frame.copy()
    scored["position_error_m"] = point_distance_components(
        actual_lon=scored["actual_LON"].to_numpy(dtype=float),
        actual_lat=scored["actual_LAT"].to_numpy(dtype=float),
        predicted_lon=scored["predicted_LON"].to_numpy(dtype=float),
        predicted_lat=scored["predicted_LAT"].to_numpy(dtype=float),
        bbox=bbox,
    )
    scored["speed_error_knots"] = np.abs(
        scored["actual_SOG"].to_numpy(dtype=float) - scored["predicted_SOG"].to_numpy(dtype=float)
    )
    scored["course_error_deg"] = [
        circular_abs_diff_degrees(actual, predicted)
        for actual, predicted in zip(
            scored["actual_COG"].to_numpy(dtype=float),
            scored["predicted_COG"].to_numpy(dtype=float),
        )
    ]

    speed_threshold = np.maximum(
        scored["predicted_SOG"].to_numpy(dtype=float) * speed_error_fraction,
        speed_error_floor_knots,
    )
    scored["speed_threshold_knots"] = speed_threshold

    warning_mask = (
        (scored["position_error_m"] > position_warning_m)
        & (scored["position_error_m"] <= position_alert_m)
        & (
            (scored["speed_error_knots"] > scored["speed_threshold_knots"])
            | (scored["course_error_deg"] > course_error_threshold_deg)
        )
    )
    alert_mask = scored["position_error_m"] > position_alert_m

    scored["severity_rank"] = np.where(alert_mask, 2, np.where(warning_mask, 1, 0))
    scored["anomaly_status"] = np.where(alert_mask, "alert", np.where(warning_mask, "warning", "no_warning"))
    return scored


def calibrate_threshold_values_from_scores(
    scored: pd.DataFrame,
    config: PaperMethodConfig,
) -> dict[str, float]:
    if scored.empty:
        return {
            "position_warning_m": float(config.position_warning_m),
            "position_alert_m": float(config.position_alert_m),
            "course_error_threshold_deg": float(config.course_error_threshold_deg),
            "speed_error_floor_knots": float(config.speed_error_floor_knots),
            "speed_error_fraction": float(config.speed_error_fraction),
        }

    position_error = scored["position_error_m"].to_numpy(dtype=float)
    course_error = scored["course_error_deg"].to_numpy(dtype=float)
    speed_error = scored["speed_error_knots"].to_numpy(dtype=float)
    predicted_sog = scored["predicted_SOG"].to_numpy(dtype=float)
    low_speed_mask = predicted_sog < 3.0
    low_speed_errors = speed_error[low_speed_mask] if low_speed_mask.any() else speed_error
    speed_ratio = speed_error / np.maximum(predicted_sog, 1e-6)

    return {
        "position_warning_m": float(max(config.position_warning_m, np.quantile(position_error, 0.95))),
        "position_alert_m": float(max(config.position_alert_m, np.quantile(position_error, 0.99))),
        "course_error_threshold_deg": float(
            max(config.course_error_threshold_deg, np.quantile(course_error, 0.99))
        ),
        "speed_error_floor_knots": float(
            max(config.speed_error_floor_knots, np.quantile(low_speed_errors, 0.99))
        ),
        "speed_error_fraction": float(
            min(
                0.25,
                max(config.speed_error_fraction, np.quantile(np.clip(speed_ratio, 0.0, 0.25), 0.99)),
            )
        ),
    }


def ensure_paper_directories(output_dir: Path, figures_dir: Path | None = None) -> None:
    ensure_directory(output_dir)
    if figures_dir is not None:
        ensure_directory(figures_dir)


def build_sequence_samples(
    frame: pd.DataFrame,
    stats: dict[str, dict[str, float]],
    sequence_length: int,
    feature_columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    feature_columns = feature_columns or PAPER_SEQUENCE_FEATURES
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    trajectory_ids: list[str] = []
    mmsi_values: list[int] = []
    target_times: list[str] = []

    for trajectory_id, group in frame.groupby("trajectory_id", sort=False):
        ordered = group.sort_values("BaseDateTime", kind="stable")
        raw_values = ordered[feature_columns].to_numpy(dtype=np.float32)
        normalized_values = normalize_sequence_values(raw_values, stats=stats, feature_columns=feature_columns)
        if normalized_values.shape[0] <= sequence_length:
            continue

        sample_count = normalized_values.shape[0] - sequence_length
        x_parts.append(
            np.stack([normalized_values[index : index + sequence_length] for index in range(sample_count)], axis=0)
        )
        y_parts.append(
            np.stack([normalized_values[index + sequence_length] for index in range(sample_count)], axis=0)
        )
        target_rows = ordered.iloc[sequence_length:]
        trajectory_ids.extend([str(trajectory_id)] * sample_count)
        mmsi_values.extend(int(value) for value in target_rows["MMSI"].tolist())
        target_times.extend(target_rows["BaseDateTime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist())

    if x_parts:
        x = np.concatenate(x_parts, axis=0).astype(np.float32)
        y = np.concatenate(y_parts, axis=0).astype(np.float32)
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


def payload_to_frame(payload: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trajectory_id": payload["trajectory_id"],
            "MMSI": payload["MMSI"].astype(int),
            "target_time": payload["target_time"],
        }
    )


def cluster_label_stats(frame: pd.DataFrame) -> dict[str, Any]:
    cluster_sizes = frame.loc[~frame["is_noise"]].groupby("cluster_id").size()
    return {
        "cluster_count": int(cluster_sizes.size),
        "largest_cluster_size": int(cluster_sizes.max()) if not cluster_sizes.empty else 0,
        "median_cluster_size": float(cluster_sizes.median()) if not cluster_sizes.empty else 0.0,
        "clustered_fraction": float((~frame["is_noise"]).mean()) if not frame.empty else 0.0,
    }
