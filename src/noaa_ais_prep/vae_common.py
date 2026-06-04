from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, VaeMethodConfig
from noaa_ais_prep.paper_method import project_lon_lat_to_local_xy
from noaa_ais_prep.utils import circular_abs_diff_degrees, classify_vessel_type_group, ensure_directory, minmax_normalize

VAE_PHYSICAL_FEATURES = ["x_m", "y_m", "SOG"]
VAE_CIRCULAR_FEATURES = ["sin_COG", "cos_COG"]
VAE_FEATURES = VAE_PHYSICAL_FEATURES + VAE_CIRCULAR_FEATURES
SCENARIO_TYPES = ["lateral_offset", "course_shift", "acceleration", "deceleration"]


def get_vae_output_paths(output_dir: Path) -> dict[str, Path]:
    windows_dir = output_dir / "windows"
    return {
        "output_dir": output_dir,
        "windows_dir": windows_dir,
        "train_windows_path": windows_dir / "train_windows.npy",
        "val_windows_path": windows_dir / "val_windows.npy",
        "test_windows_path": windows_dir / "test_windows.npy",
        "train_index_path": windows_dir / "train_windows.parquet",
        "val_index_path": windows_dir / "val_windows.parquet",
        "test_index_path": windows_dir / "test_windows.parquet",
        "split_path": windows_dir / "split_mmsi.csv",
        "normalization_stats_path": output_dir / "normalization_stats.json",
        "best_model_path": output_dir / "best_beta_vae.pt",
        "training_summary_path": output_dir / "training_summary.json",
        "run_manifest_path": output_dir / "run_manifest.json",
        "runs_dir": output_dir / "runs",
        "window_latent_embeddings_path": output_dir / "window_latent_embeddings.parquet",
        "trajectory_latent_embeddings_path": output_dir / "trajectory_latent_embeddings.parquet",
        "clusters_path": output_dir / "trajectory_clusters.parquet",
        "cluster_summary_path": output_dir / "cluster_summary.json",
        "clean_val_scores_path": output_dir / "clean_val_scores.parquet",
        "clean_test_scores_path": output_dir / "clean_test_scores.parquet",
        "synthetic_val_anomalies_path": output_dir / "synthetic_val_anomalies.parquet",
        "synthetic_test_anomalies_path": output_dir / "synthetic_test_anomalies.parquet",
        "synthetic_val_windows_path": windows_dir / "synthetic_val_windows.npy",
        "synthetic_test_windows_path": windows_dir / "synthetic_test_windows.npy",
        "synthetic_val_index_path": windows_dir / "synthetic_val_windows.parquet",
        "synthetic_test_index_path": windows_dir / "synthetic_test_windows.parquet",
        "synthetic_val_scores_path": output_dir / "synthetic_val_scores.parquet",
        "synthetic_test_scores_path": output_dir / "synthetic_test_scores.parquet",
        "synthetic_val_evaluation_path": output_dir / "synthetic_val_evaluation.json",
        "synthetic_test_evaluation_path": output_dir / "synthetic_test_evaluation.json",
        "real_scores_path": output_dir / "real_window_scores.parquet",
        "manual_review_path": output_dir / "manual_review_candidates.parquet",
        "thresholds_path": output_dir / "vae_thresholds.json",
        "report_path": output_dir / "vae_method_report.md",
    }


def ensure_vae_directories(output_dir: Path) -> None:
    paths = get_vae_output_paths(output_dir)
    ensure_directory(paths["output_dir"])
    ensure_directory(paths["windows_dir"])
    ensure_directory(paths["runs_dir"])


def reference_point_from_bbox(bbox: BBox) -> tuple[float, float]:
    return (bbox.min_lon + bbox.max_lon) / 2.0, (bbox.min_lat + bbox.max_lat) / 2.0


def add_vae_features(frame: pd.DataFrame, bbox: BBox) -> pd.DataFrame:
    reference_lon, reference_lat = reference_point_from_bbox(bbox)
    x_m, y_m = project_lon_lat_to_local_xy(
        frame["LON"].to_numpy(dtype=float),
        frame["LAT"].to_numpy(dtype=float),
        reference_lon=reference_lon,
        reference_lat=reference_lat,
    )
    enriched = frame.copy()
    cog_rad = np.deg2rad(enriched["COG"].to_numpy(dtype=float) % 360.0)
    enriched["x_m"] = x_m
    enriched["y_m"] = y_m
    enriched["sin_COG"] = np.sin(cog_rad)
    enriched["cos_COG"] = np.cos(cog_rad)
    if "vessel_type_group" not in enriched.columns:
        vessel_types = enriched["VesselType"] if "VesselType" in enriched.columns else pd.Series([np.nan] * len(enriched))
        enriched["vessel_type_group"] = [
            classify_vessel_type_group(value) for value in vessel_types
        ]
    return enriched


def compute_vae_feature_stats(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for column in VAE_PHYSICAL_FEATURES:
        stats[column] = {
            "min": float(frame[column].min()),
            "max": float(frame[column].max()),
        }
    stats["sin_COG"] = {"min": -1.0, "max": 1.0}
    stats["cos_COG"] = {"min": -1.0, "max": 1.0}
    return stats


def normalize_vae_values(
    values: np.ndarray,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str] | None = None,
) -> np.ndarray:
    feature_columns = feature_columns or VAE_FEATURES
    normalized = values.astype(np.float32).copy()
    for index, column in enumerate(feature_columns):
        if column in VAE_PHYSICAL_FEATURES:
            normalized[..., index] = minmax_normalize(
                normalized[..., index].astype(float),
                min_value=stats[column]["min"],
                max_value=stats[column]["max"],
            )
    return normalized.astype(np.float32)


def denormalize_vae_values(
    values: np.ndarray,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str] | None = None,
) -> np.ndarray:
    feature_columns = feature_columns or VAE_FEATURES
    restored = values.astype(np.float64).copy()
    for index, column in enumerate(feature_columns):
        if column not in VAE_PHYSICAL_FEATURES:
            continue
        min_value = stats[column]["min"]
        max_value = stats[column]["max"]
        scale = max_value - min_value
        restored[..., index] = min_value if scale == 0 else restored[..., index] * scale + min_value
    return restored


def cog_degrees_from_sin_cos(sin_values: np.ndarray, cos_values: np.ndarray) -> np.ndarray:
    return (np.rad2deg(np.arctan2(sin_values, cos_values)) + 360.0) % 360.0


def reconstruction_components(
    actual: np.ndarray,
    reconstructed: np.ndarray,
    stats: dict[str, dict[str, float]],
    feature_columns: list[str] | None = None,
) -> pd.DataFrame:
    feature_columns = feature_columns or VAE_FEATURES
    actual_real = denormalize_vae_values(actual, stats=stats, feature_columns=feature_columns)
    recon_real = denormalize_vae_values(reconstructed, stats=stats, feature_columns=feature_columns)
    column_index = {column: index for index, column in enumerate(feature_columns)}
    position_error = np.sqrt(
        (actual_real[:, :, column_index["x_m"]] - recon_real[:, :, column_index["x_m"]]) ** 2
        + (actual_real[:, :, column_index["y_m"]] - recon_real[:, :, column_index["y_m"]]) ** 2
    )
    sog_error = np.abs(actual_real[:, :, column_index["SOG"]] - recon_real[:, :, column_index["SOG"]])
    actual_cog = cog_degrees_from_sin_cos(
        actual_real[:, :, column_index["sin_COG"]],
        actual_real[:, :, column_index["cos_COG"]],
    )
    recon_cog = cog_degrees_from_sin_cos(
        recon_real[:, :, column_index["sin_COG"]],
        recon_real[:, :, column_index["cos_COG"]],
    )
    course_error = np.vectorize(circular_abs_diff_degrees)(actual_cog, recon_cog)
    return pd.DataFrame(
        {
            "position_reconstruction_error_m": position_error.mean(axis=1),
            "max_position_reconstruction_error_m": position_error.max(axis=1),
            "sog_reconstruction_error_knots": sog_error.mean(axis=1),
            "course_reconstruction_error_deg": course_error.mean(axis=1),
        }
    )


def kl_divergence(mu: np.ndarray, logvar: np.ndarray) -> np.ndarray:
    return -0.5 * np.sum(1.0 + logvar - np.square(mu) - np.exp(logvar), axis=1)


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    labels_bool = labels.astype(bool)
    predicted = scores >= threshold
    tp = int(np.logical_and(predicted, labels_bool).sum())
    fp = int(np.logical_and(predicted, ~labels_bool).sum())
    fn = int(np.logical_and(~predicted, labels_bool).sum())
    tn = int(np.logical_and(~predicted, ~labels_bool).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    false_positive_rate = fp / max(fp + tn, 1)
    return {
        "true_positive_rows": float(tp),
        "false_positive_rows": float(fp),
        "false_negative_rows": float(fn),
        "true_negative_rows": float(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(false_positive_rate),
    }


def recall_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    labels_bool = labels.astype(bool)
    if not labels_bool.any():
        return 0.0
    normal_scores = scores[~labels_bool]
    if normal_scores.size == 0:
        return 1.0
    threshold = float(np.quantile(normal_scores, max(0.0, min(1.0, 1.0 - target_fpr))))
    return float((scores[labels_bool] >= threshold).mean())


def auc_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    if np.unique(labels.astype(int)).size < 2:
        return {"auroc": 0.0, "auprc": 0.0}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
    except ImportError:
        return {"auroc": 0.0, "auprc": 0.0}
    return {
        "auroc": float(roc_auc_score(labels.astype(int), scores)),
        "auprc": float(average_precision_score(labels.astype(int), scores)),
    }


def vessel_hours_from_windows(window_count: int, window_stride_minutes: int) -> float:
    return float(window_count * max(window_stride_minutes, 1) / 60.0)


def score_summary(
    frame: pd.DataFrame,
    threshold: float,
    window_stride_minutes: int,
) -> dict[str, Any]:
    labels = frame["is_anomaly_window"].to_numpy(dtype=bool)
    scores = frame["vae_score"].to_numpy(dtype=float)
    metrics = binary_metrics(labels, scores, threshold=threshold)
    metrics.update(auc_metrics(labels, scores))
    metrics["recall_at_1pct_fpr"] = recall_at_fpr(labels, scores, 0.01)
    metrics["recall_at_3pct_fpr"] = recall_at_fpr(labels, scores, 0.03)
    metrics["recall_at_5pct_fpr"] = recall_at_fpr(labels, scores, 0.05)
    metrics["threshold"] = float(threshold)
    metrics["rows"] = int(frame.shape[0])
    metrics["anomaly_rows"] = int(labels.sum())
    metrics["detected_anomaly_rows"] = int(((scores >= threshold) & labels).sum())
    metrics["missed_anomaly_rows"] = int(((scores < threshold) & labels).sum())
    metrics["false_positives_per_vessel_hour"] = float(
        metrics["false_positive_rows"] / max(vessel_hours_from_windows((~labels).sum(), window_stride_minutes), 1e-12)
    )
    return metrics


def scenario_summaries(frame: pd.DataFrame, threshold: float, window_stride_minutes: int) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    if "scenario_type" not in frame.columns:
        return summaries
    for scenario_type, group in frame.groupby("scenario_type", sort=True):
        summaries.append(
            {
                "scenario_type": str(scenario_type),
                **score_summary(group, threshold=threshold, window_stride_minutes=window_stride_minutes),
            }
        )
    return summaries


def detection_delay_minutes(frame: pd.DataFrame, threshold: float) -> float:
    if "anomaly_start_time" not in frame.columns:
        return math.nan
    detected = frame.loc[(frame["vae_score"] >= threshold) & frame["is_anomaly_window"]].copy()
    if detected.empty:
        return math.nan
    detected["window_start_time"] = pd.to_datetime(detected["window_start_time"], utc=True)
    detected["anomaly_start_time"] = pd.to_datetime(detected["anomaly_start_time"], utc=True)
    delays = (
        detected.groupby(["trajectory_id", "scenario_type"], sort=False)
        .apply(lambda group: (group["window_start_time"].min() - group["anomaly_start_time"].min()).total_seconds() / 60.0)
        .to_numpy(dtype=float)
    )
    return float(np.nanmean(np.maximum(delays, 0.0))) if delays.size else math.nan


def validate_vae_config(config: VaeMethodConfig) -> None:
    if config.feature_columns != VAE_FEATURES:
        raise ValueError(f"vae_method.feature_columns must be {VAE_FEATURES}.")
    if config.window_length_minutes < 3:
        raise ValueError("vae_method.window_length_minutes must be at least 3.")
    if config.window_stride_minutes < 1:
        raise ValueError("vae_method.window_stride_minutes must be at least 1.")
    if not 0.0 < config.synthetic_duration_fraction_min <= 1.0:
        raise ValueError("vae_method.synthetic_duration_fraction_min must be in (0, 1].")
    if not 0.0 < config.synthetic_duration_fraction_max <= 1.0:
        raise ValueError("vae_method.synthetic_duration_fraction_max must be in (0, 1].")
    if config.synthetic_duration_fraction_min > config.synthetic_duration_fraction_max:
        raise ValueError(
            "vae_method.synthetic_duration_fraction_min must be <= synthetic_duration_fraction_max."
        )
    if not 0.0 < config.synthetic_window_label_min_fraction <= 1.0:
        raise ValueError("vae_method.synthetic_window_label_min_fraction must be in (0, 1].")
    if not config.latent_dim_candidates:
        raise ValueError("vae_method.latent_dim_candidates must not be empty.")
    if not config.beta_candidates:
        raise ValueError("vae_method.beta_candidates must not be empty.")
    if not 0.0 < config.threshold_quantile < 1.0:
        raise ValueError("vae_method.threshold_quantile must be between 0 and 1.")
