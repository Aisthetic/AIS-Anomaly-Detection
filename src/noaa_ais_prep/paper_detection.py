from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_common import (
    PAPER_SEQUENCE_FEATURES,
    SCENARIO_TYPES,
    build_sequence_samples,
    calibrate_threshold_values_from_scores,
    denormalize_vector,
    get_paper_output_paths,
    score_prediction_rows,
)
from noaa_ais_prep.paper_method import EARTH_RADIUS_M, project_lon_lat_to_local_xy
from noaa_ais_prep.paper_training import _import_torch, build_model, load_npz_bundle, load_val_samples, select_device
from noaa_ais_prep.utils import configure_logging, read_json, write_json

LOGGER = logging.getLogger(__name__)
MIN_MEANINGFUL_INJECTION_STEP_M = 10.0
MIN_MEANINGFUL_INJECTION_SOG_KNOTS = 0.5


def inverse_project_local_xy_to_lon_lat(
    x_m: np.ndarray,
    y_m: np.ndarray,
    reference_lon: float,
    reference_lat: float,
) -> tuple[np.ndarray, np.ndarray]:
    ref_lon_rad = math.radians(reference_lon)
    ref_lat_rad = math.radians(reference_lat)
    lon = np.rad2deg(x_m / (EARTH_RADIUS_M * math.cos(ref_lat_rad)) + ref_lon_rad)
    lat = np.rad2deg(y_m / EARTH_RADIUS_M + ref_lat_rad)
    return lon, lat


def _reference_point_from_bbox(bbox: BBox) -> tuple[float, float]:
    return (bbox.min_lon + bbox.max_lon) / 2.0, (bbox.min_lat + bbox.max_lat) / 2.0


def _predict_array(
    model: Any,
    x_array: np.ndarray,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    torch, _, _, _ = _import_torch()
    outputs: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, x_array.shape[0], batch_size):
            batch = torch.from_numpy(x_array[start : start + batch_size]).to(device=device, dtype=torch.float32)
            pred = model(batch).detach().cpu().numpy()
            outputs.append(pred)
    return np.concatenate(outputs, axis=0) if outputs else np.empty((0, len(PAPER_SEQUENCE_FEATURES)), dtype=np.float32)


def load_trained_model(output_dir: Path, config: PaperMethodConfig, device_name: str = "auto") -> tuple[Any, Any]:
    torch, _, _, _ = _import_torch()
    device = select_device(torch, device_name)
    model = build_model(config)
    checkpoint = torch.load(
        get_paper_output_paths(output_dir)["best_model_path"],
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device


def predict_sequence_payload(
    payload: dict[str, np.ndarray],
    output_dir: Path,
    config: PaperMethodConfig,
    bbox: BBox,
    device_name: str = "auto",
    threshold_values: dict[str, float] | None = None,
) -> pd.DataFrame:
    paths = get_paper_output_paths(output_dir)
    stats_payload = read_json(paths["normalization_stats_path"])
    stats = stats_payload["stats"]
    model, device = load_trained_model(output_dir=output_dir, config=config, device_name=device_name)
    batch_size = config.batch_size_gpu if device.type == "cuda" else config.batch_size_cpu
    predicted = _predict_array(model=model, x_array=payload["X"], device=device, batch_size=batch_size)

    actual = denormalize_vector(payload["y"], stats=stats, feature_columns=PAPER_SEQUENCE_FEATURES)
    restored_pred = denormalize_vector(predicted, stats=stats, feature_columns=PAPER_SEQUENCE_FEATURES)
    frame = pd.DataFrame(
        {
            "trajectory_id": payload["trajectory_id"].astype(str),
            "MMSI": payload["MMSI"].astype(int),
            "target_time": payload["target_time"].astype(str),
            "actual_LON": actual[:, 0],
            "actual_LAT": actual[:, 1],
            "actual_SOG": actual[:, 2],
            "actual_COG": actual[:, 3] % 360.0,
            "predicted_LON": restored_pred[:, 0],
            "predicted_LAT": restored_pred[:, 1],
            "predicted_SOG": restored_pred[:, 2],
            "predicted_COG": restored_pred[:, 3] % 360.0,
        }
    )
    return score_prediction_rows(frame=frame, bbox=bbox, config=config, threshold_values=threshold_values)


def default_threshold_values(config: PaperMethodConfig) -> dict[str, float]:
    return {
        "position_warning_m": float(config.position_warning_m),
        "position_alert_m": float(config.position_alert_m),
        "course_error_threshold_deg": float(config.course_error_threshold_deg),
        "speed_error_floor_knots": float(config.speed_error_floor_knots),
        "speed_error_fraction": float(config.speed_error_fraction),
    }


def load_threshold_values(output_dir: Path, config: PaperMethodConfig) -> dict[str, float]:
    thresholds_path = get_paper_output_paths(output_dir)["calibrated_thresholds_path"]
    if thresholds_path.exists():
        payload = read_json(thresholds_path)
        return {
            "position_warning_m": float(payload["position_warning_m"]),
            "position_alert_m": float(payload["position_alert_m"]),
            "course_error_threshold_deg": float(payload["course_error_threshold_deg"]),
            "speed_error_floor_knots": float(payload["speed_error_floor_knots"]),
            "speed_error_fraction": float(payload["speed_error_fraction"]),
        }
    return default_threshold_values(config)


def calibrate_detection_thresholds(
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, float]:
    paths = get_paper_output_paths(output_dir)
    if paths["calibrated_thresholds_path"].exists() and not overwrite:
        return load_threshold_values(output_dir=output_dir, config=config)

    val_payload, _, _ = load_val_samples(output_dir=output_dir)
    scored = predict_sequence_payload(
        payload=val_payload,
        output_dir=output_dir,
        config=config,
        bbox=bbox,
        device_name=device_name,
        threshold_values=default_threshold_values(config),
    )
    calibrated = calibrate_threshold_values_from_scores(scored=scored, config=config)
    write_json(paths["calibrated_thresholds_path"], calibrated)
    return calibrated


def build_real_anomaly_scores(
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
    threshold_values: dict[str, float] | None = None,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if paths["real_scores_path"].exists() and paths["manual_review_path"].exists() and not overwrite:
        LOGGER.info("Using existing paper real-anomaly outputs in %s", output_dir)
        return {
            "real_scores_path": paths["real_scores_path"],
            "manual_review_path": paths["manual_review_path"],
        }

    payload = load_npz_bundle(paths["test_npz_path"])
    active_thresholds = threshold_values or load_threshold_values(output_dir=output_dir, config=config)
    scored = predict_sequence_payload(
        payload=payload,
        output_dir=output_dir,
        config=config,
        bbox=bbox,
        device_name=device_name,
        threshold_values=active_thresholds,
    )
    scored.to_parquet(paths["real_scores_path"], index=False)

    aggregated = (
        scored.assign(flagged=lambda frame: frame["severity_rank"] > 0)
        .groupby(["trajectory_id", "MMSI"], sort=False)
        .agg(
            max_severity_rank=("severity_rank", "max"),
            flagged_points=("flagged", "sum"),
            max_position_error_m=("position_error_m", "max"),
            mean_position_error_m=("position_error_m", "mean"),
            first_target_time=("target_time", "min"),
            last_target_time=("target_time", "max"),
        )
        .reset_index()
        .sort_values(
            ["max_severity_rank", "flagged_points", "max_position_error_m"],
            ascending=[False, False, False],
            kind="stable",
        )
    )
    manual_review = aggregated.head(50).reset_index(drop=True)
    manual_review.to_parquet(paths["manual_review_path"], index=False)
    LOGGER.info("Saved real anomaly scores to %s", paths["real_scores_path"])
    return {
        "real_scores_path": paths["real_scores_path"],
        "manual_review_path": paths["manual_review_path"],
    }


def _local_xy_columns(frame: pd.DataFrame, bbox: BBox) -> pd.DataFrame:
    reference_lon, reference_lat = _reference_point_from_bbox(bbox)
    x_m, y_m = project_lon_lat_to_local_xy(
        frame["LON"].to_numpy(dtype=float),
        frame["LAT"].to_numpy(dtype=float),
        reference_lon=reference_lon,
        reference_lat=reference_lat,
    )
    local = frame.copy()
    local["x_m"] = x_m
    local["y_m"] = y_m
    return local


def _apply_downstream_translation(local: pd.DataFrame, start_idx: int, end_idx: int, new_end_x: float, new_end_y: float) -> pd.DataFrame:
    updated = local.copy()
    delta_x = new_end_x - float(local.at[end_idx, "x_m"])
    delta_y = new_end_y - float(local.at[end_idx, "y_m"])
    if end_idx + 1 < len(updated):
        updated.loc[end_idx + 1 :, "x_m"] = updated.loc[end_idx + 1 :, "x_m"].to_numpy(dtype=float) + delta_x
        updated.loc[end_idx + 1 :, "y_m"] = updated.loc[end_idx + 1 :, "y_m"].to_numpy(dtype=float) + delta_y
    updated.at[end_idx, "x_m"] = new_end_x
    updated.at[end_idx, "y_m"] = new_end_y
    return updated


def _step_distance_m(sog_knots: float) -> float:
    return max(float(sog_knots), 0.0) * 1852.0 / 60.0


def _course_to_dxdy(course_deg: float, step_m: float) -> tuple[float, float]:
    radians = math.radians(course_deg % 360.0)
    return step_m * math.sin(radians), step_m * math.cos(radians)


def _point_step_lengths_m(local: pd.DataFrame) -> np.ndarray:
    x_values = local["x_m"].to_numpy(dtype=float)
    y_values = local["y_m"].to_numpy(dtype=float)
    step_lengths = np.zeros(len(local), dtype=float)
    if len(local) > 1:
        step_lengths[1:] = np.sqrt(np.diff(x_values) ** 2 + np.diff(y_values) ** 2)
    return step_lengths


def _segment_activity_score(
    local: pd.DataFrame,
    step_lengths_m: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> float:
    segment_steps = step_lengths_m[start_idx : end_idx + 1]
    max_step_m = float(segment_steps.max()) if segment_steps.size else 0.0
    max_sog = float(local.loc[start_idx:end_idx, "SOG"].max())
    return max(max_step_m, _step_distance_m(max_sog))


def _select_injection_span(
    local: pd.DataFrame,
    rng: np.random.Generator,
    sequence_length: int,
    duration: int,
) -> tuple[int, int, float]:
    last_start = max(sequence_length, len(local) - duration)
    candidate_starts = list(range(sequence_length, last_start + 1))
    if not candidate_starts:
        start_idx = min(sequence_length, max(len(local) - duration, 0))
        end_idx = min(start_idx + duration - 1, len(local) - 1)
        return start_idx, end_idx, 0.0

    step_lengths_m = _point_step_lengths_m(local)
    scored_candidates: list[tuple[int, float]] = []
    for start_idx in candidate_starts:
        end_idx = min(start_idx + duration - 1, len(local) - 1)
        scored_candidates.append(
            (start_idx, _segment_activity_score(local=local, step_lengths_m=step_lengths_m, start_idx=start_idx, end_idx=end_idx))
        )

    active_candidates = [item for item in scored_candidates if item[1] >= MIN_MEANINGFUL_INJECTION_STEP_M]
    candidate_pool = active_candidates or scored_candidates
    max_activity = max(score for _, score in candidate_pool)
    best_candidates = [start_idx for start_idx, score in candidate_pool if math.isclose(score, max_activity, rel_tol=0.0, abs_tol=1e-9)]
    start_idx = int(rng.choice(best_candidates))
    end_idx = min(start_idx + duration - 1, len(local) - 1)
    return start_idx, end_idx, float(max_activity)


def _reference_direction_vector(local: pd.DataFrame, start_idx: int, end_idx: int) -> tuple[float, float]:
    x_values = local["x_m"].to_numpy(dtype=float)
    y_values = local["y_m"].to_numpy(dtype=float)
    for idx in range(start_idx, min(end_idx + 1, len(local))):
        if idx <= 0:
            continue
        delta_x = float(x_values[idx] - x_values[idx - 1])
        delta_y = float(y_values[idx] - y_values[idx - 1])
        if math.hypot(delta_x, delta_y) >= MIN_MEANINGFUL_INJECTION_STEP_M:
            return delta_x, delta_y
    if start_idx > 0:
        delta_x = float(x_values[start_idx] - x_values[start_idx - 1])
        delta_y = float(y_values[start_idx] - y_values[start_idx - 1])
        if math.hypot(delta_x, delta_y) >= MIN_MEANINGFUL_INJECTION_STEP_M:
            return delta_x, delta_y
    fallback_course = float(local.at[start_idx, "COG"]) if "COG" in local.columns else 90.0
    fallback_x, fallback_y = _course_to_dxdy(fallback_course, 1.0)
    if math.hypot(fallback_x, fallback_y) > 1e-9:
        return fallback_x, fallback_y
    return 1.0, 0.0


def _ensure_anomaly_segment_has_motion(local: pd.DataFrame, start_idx: int, end_idx: int) -> pd.DataFrame:
    segment = local.loc[start_idx:end_idx, ["x_m", "y_m"]].to_numpy(dtype=float)
    if segment.shape[0] <= 1:
        return local
    spread = np.sqrt(((segment - segment[0]) ** 2).sum(axis=1))
    if float(spread.max()) >= 1e-6:
        return local

    updated = local.copy()
    direction_x, direction_y = _reference_direction_vector(updated, start_idx=start_idx, end_idx=end_idx)
    norm = math.hypot(direction_x, direction_y) or 1.0
    unit_x = direction_x / norm
    unit_y = direction_y / norm
    drift_speed_knots = max(float(updated.loc[start_idx:end_idx, "SOG"].max()), MIN_MEANINGFUL_INJECTION_SOG_KNOTS)
    drift_step_m = max(_step_distance_m(drift_speed_knots), MIN_MEANINGFUL_INJECTION_STEP_M)

    previous_x = float(updated.at[start_idx - 1, "x_m"]) if start_idx > 0 else float(updated.at[start_idx, "x_m"])
    previous_y = float(updated.at[start_idx - 1, "y_m"]) if start_idx > 0 else float(updated.at[start_idx, "y_m"])
    for idx in range(start_idx, end_idx + 1):
        updated.at[idx, "SOG"] = max(float(updated.at[idx, "SOG"]), MIN_MEANINGFUL_INJECTION_SOG_KNOTS)
        previous_x = previous_x + unit_x * drift_step_m
        previous_y = previous_y + unit_y * drift_step_m
        updated.at[idx, "x_m"] = previous_x
        updated.at[idx, "y_m"] = previous_y
    return _apply_downstream_translation(updated, start_idx=start_idx, end_idx=end_idx, new_end_x=previous_x, new_end_y=previous_y)


def inject_anomaly_into_trajectory(
    trajectory: pd.DataFrame,
    bbox: BBox,
    rng: np.random.Generator,
    scenario_type: str,
    sequence_length: int,
    duration_bounds: tuple[int, int] | None = None,
) -> pd.DataFrame:
    local = _local_xy_columns(trajectory.sort_values("BaseDateTime", kind="stable").reset_index(drop=True), bbox=bbox)
    length = len(local)
    if length < sequence_length + 3:
        local["scenario_type"] = scenario_type
        local["is_injected_anomaly"] = False
        local["anomaly_value"] = np.nan
        local["anomaly_start_time"] = pd.NaT
        local["anomaly_end_time"] = pd.NaT
        return local.drop(columns=["x_m", "y_m"])

    if duration_bounds is not None:
        min_duration, max_duration = duration_bounds
        min_duration = max(int(min_duration), 1)
        max_duration = max(int(max_duration), min_duration)
        duration = int(rng.integers(min_duration, max_duration + 1))
    elif scenario_type == "lateral_offset":
        duration = int(rng.integers(3, 11))
    elif scenario_type == "course_shift":
        duration = int(rng.integers(3, 9))
    else:
        duration = int(rng.integers(3, 7))
    duration = min(duration, max(length - sequence_length - 1, 1))
    start_idx, end_idx, segment_activity = _select_injection_span(
        local=local,
        rng=rng,
        sequence_length=sequence_length,
        duration=duration,
    )

    anomaly_mask = np.zeros(length, dtype=bool)
    anomaly_mask[start_idx : end_idx + 1] = True
    local["scenario_type"] = scenario_type
    local["is_injected_anomaly"] = anomaly_mask
    local["anomaly_start_time"] = pd.NaT
    local["anomaly_end_time"] = pd.NaT
    local["anomaly_start_time"] = pd.Timestamp(local["BaseDateTime"].iloc[start_idx])
    local["anomaly_end_time"] = pd.Timestamp(local["BaseDateTime"].iloc[end_idx])

    if scenario_type == "lateral_offset":
        magnitude = float(rng.uniform(200.0, 400.0))
        sign = float(rng.choice([-1.0, 1.0]))
        base_dx, base_dy = _reference_direction_vector(local=local, start_idx=start_idx, end_idx=end_idx)
        norm = math.hypot(base_dx, base_dy) or 1.0
        offset_dx = sign * (-base_dy / norm) * magnitude
        offset_dy = sign * (base_dx / norm) * magnitude
        local.loc[start_idx:, "x_m"] = local.loc[start_idx:, "x_m"].to_numpy(dtype=float) + offset_dx
        local.loc[start_idx:, "y_m"] = local.loc[start_idx:, "y_m"].to_numpy(dtype=float) + offset_dy
        local["anomaly_value"] = magnitude
    elif scenario_type == "course_shift":
        delta_deg = float(rng.uniform(20.0, 60.0) * rng.choice([-1.0, 1.0]))
        updated = local.copy()
        previous_x = float(updated.at[start_idx - 1, "x_m"])
        previous_y = float(updated.at[start_idx - 1, "y_m"])
        segment_max_sog_knots = float(updated.loc[start_idx:end_idx, "SOG"].max())
        fallback_speed_knots = (
            max(float(updated.loc[start_idx:end_idx, "SOG"].max()), 1.0)
            if segment_activity < MIN_MEANINGFUL_INJECTION_STEP_M or segment_max_sog_knots < MIN_MEANINGFUL_INJECTION_SOG_KNOTS
            else 0.0
        )
        for idx in range(start_idx, end_idx + 1):
            new_cog = (float(updated.at[idx, "COG"]) + delta_deg) % 360.0
            updated.at[idx, "COG"] = new_cog
            updated.at[idx, "Heading"] = new_cog
            if fallback_speed_knots > 0.0 and float(updated.at[idx, "SOG"]) < fallback_speed_knots:
                updated.at[idx, "SOG"] = fallback_speed_knots
            step_m = _step_distance_m(float(updated.at[idx, "SOG"]))
            delta_x, delta_y = _course_to_dxdy(new_cog, step_m)
            previous_x = previous_x + delta_x
            previous_y = previous_y + delta_y
            updated.at[idx, "x_m"] = previous_x
            updated.at[idx, "y_m"] = previous_y
        local = _apply_downstream_translation(updated, start_idx=start_idx, end_idx=end_idx, new_end_x=previous_x, new_end_y=previous_y)
        local["anomaly_value"] = abs(delta_deg)
    elif scenario_type == "acceleration":
        factor = float(rng.uniform(1.3, 2.0))
        updated = local.copy()
        previous_x = float(updated.at[start_idx - 1, "x_m"])
        previous_y = float(updated.at[start_idx - 1, "y_m"])
        segment_max_sog_knots = float(updated.loc[start_idx:end_idx, "SOG"].max())
        fallback_speed_knots = max(float(updated.loc[start_idx:end_idx, "SOG"].max()), 1.0)
        for idx in range(start_idx, end_idx + 1):
            base_speed_knots = max(
                float(updated.at[idx, "SOG"]),
                fallback_speed_knots
                if segment_activity < MIN_MEANINGFUL_INJECTION_STEP_M or segment_max_sog_knots < MIN_MEANINGFUL_INJECTION_SOG_KNOTS
                else 0.0,
            )
            updated.at[idx, "SOG"] = base_speed_knots * factor
            step_m = _step_distance_m(float(updated.at[idx, "SOG"]))
            delta_x, delta_y = _course_to_dxdy(float(updated.at[idx, "COG"]), step_m)
            previous_x = previous_x + delta_x
            previous_y = previous_y + delta_y
            updated.at[idx, "x_m"] = previous_x
            updated.at[idx, "y_m"] = previous_y
        local = _apply_downstream_translation(updated, start_idx=start_idx, end_idx=end_idx, new_end_x=previous_x, new_end_y=previous_y)
        local["anomaly_value"] = factor
    else:
        target_speed = float(rng.uniform(0.0, 2.0))
        updated = local.copy()
        previous_x = float(updated.at[start_idx - 1, "x_m"])
        previous_y = float(updated.at[start_idx - 1, "y_m"])
        for idx in range(start_idx, end_idx + 1):
            updated.at[idx, "SOG"] = target_speed
            step_m = _step_distance_m(float(updated.at[idx, "SOG"]))
            delta_x, delta_y = _course_to_dxdy(float(updated.at[idx, "COG"]), step_m)
            previous_x = previous_x + delta_x
            previous_y = previous_y + delta_y
            updated.at[idx, "x_m"] = previous_x
            updated.at[idx, "y_m"] = previous_y
        local = _apply_downstream_translation(updated, start_idx=start_idx, end_idx=end_idx, new_end_x=previous_x, new_end_y=previous_y)
        local["anomaly_value"] = target_speed

    local = _ensure_anomaly_segment_has_motion(local, start_idx=start_idx, end_idx=end_idx)

    reference_lon, reference_lat = _reference_point_from_bbox(bbox)
    lon, lat = inverse_project_local_xy_to_lon_lat(
        local["x_m"].to_numpy(dtype=float),
        local["y_m"].to_numpy(dtype=float),
        reference_lon=reference_lon,
        reference_lat=reference_lat,
    )
    local["LON"] = lon
    local["LAT"] = lat
    return local.drop(columns=["x_m", "y_m"])


def build_synthetic_anomaly_corpus(
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    overwrite: bool = False,
) -> Path:
    paths = get_paper_output_paths(output_dir)
    if paths["synthetic_anomalies_path"].exists() and not overwrite:
        LOGGER.info("Using existing synthetic anomaly corpus at %s", paths["synthetic_anomalies_path"])
        return paths["synthetic_anomalies_path"]

    normal_test = pd.read_parquet(paths["normal_test_path"])
    stats_payload = read_json(paths["normalization_stats_path"])
    sequence_length = int(stats_payload["sequence_length"])
    rng = np.random.default_rng(config.synthetic_seed)

    synthetic_groups: list[pd.DataFrame] = []
    trajectory_ids = normal_test["trajectory_id"].drop_duplicates().astype(str).tolist()
    for index, trajectory_id in enumerate(trajectory_ids):
        scenario_type = SCENARIO_TYPES[index % len(SCENARIO_TYPES)]
        group = normal_test.loc[normal_test["trajectory_id"].astype(str).eq(trajectory_id)].copy()
        synthetic_groups.append(
            inject_anomaly_into_trajectory(
                trajectory=group,
                bbox=bbox,
                rng=rng,
                scenario_type=scenario_type,
                sequence_length=sequence_length,
            )
        )

    synthetic = pd.concat(synthetic_groups, ignore_index=True) if synthetic_groups else normal_test.iloc[0:0].copy()
    synthetic.to_parquet(paths["synthetic_anomalies_path"], index=False)
    LOGGER.info("Saved synthetic anomaly corpus to %s", paths["synthetic_anomalies_path"])
    return paths["synthetic_anomalies_path"]


def evaluate_synthetic_anomalies(
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
    threshold_values: dict[str, float] | None = None,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if (
        paths["synthetic_anomalies_path"].exists()
        and paths["synthetic_detection_path"].exists()
        and paths["synthetic_evaluation_path"].exists()
        and not overwrite
    ):
        LOGGER.info("Using existing synthetic anomaly evaluation outputs in %s", output_dir)
        return {
            "synthetic_anomalies_path": paths["synthetic_anomalies_path"],
            "synthetic_detection_path": paths["synthetic_detection_path"],
            "synthetic_evaluation_path": paths["synthetic_evaluation_path"],
        }

    synthetic_path = build_synthetic_anomaly_corpus(output_dir=output_dir, bbox=bbox, config=config, overwrite=overwrite)
    synthetic = pd.read_parquet(synthetic_path)
    stats_payload = read_json(paths["normalization_stats_path"])
    payload = build_sequence_samples(
        frame=synthetic,
        stats=stats_payload["stats"],
        sequence_length=int(stats_payload["sequence_length"]),
        feature_columns=PAPER_SEQUENCE_FEATURES,
    )
    active_thresholds = threshold_values or load_threshold_values(output_dir=output_dir, config=config)
    scored = predict_sequence_payload(
        payload=payload,
        output_dir=output_dir,
        config=config,
        bbox=bbox,
        device_name=device_name,
        threshold_values=active_thresholds,
    )
    labels = synthetic[["trajectory_id", "BaseDateTime", "scenario_type", "is_injected_anomaly", "anomaly_value"]].copy()
    labels["target_time"] = labels["BaseDateTime"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    labels = labels.drop(columns=["BaseDateTime"])
    scored = scored.merge(labels, on=["trajectory_id", "target_time"], how="left")
    scored["is_injected_anomaly"] = scored["is_injected_anomaly"].fillna(False)
    scored.to_parquet(paths["synthetic_detection_path"], index=False)

    anomaly_points = scored.loc[scored["is_injected_anomaly"]]
    detected_mask = anomaly_points["severity_rank"] > 0
    scenario_summary_rows: list[dict[str, Any]] = []
    for scenario_type, frame in scored.groupby("scenario_type", dropna=False, sort=False):
        scenario_summary_rows.append(
            {
                "scenario_type": scenario_type,
                "rows": int(frame.shape[0]),
                "anomaly_rows": int(frame["is_injected_anomaly"].sum()),
                "detected_anomaly_rows": int(((frame["severity_rank"] > 0) & frame["is_injected_anomaly"]).sum()),
                "missed_anomaly_rows": int(((frame["severity_rank"] == 0) & frame["is_injected_anomaly"]).sum()),
                "false_positive_rows": int(((frame["severity_rank"] > 0) & ~frame["is_injected_anomaly"]).sum()),
                "alert_rows": int(frame["anomaly_status"].eq("alert").sum()),
                "warning_rows": int(frame["anomaly_status"].eq("warning").sum()),
            }
        )
    scenario_summary = pd.DataFrame(scenario_summary_rows)

    summary = {
        "total_rows": int(scored.shape[0]),
        "total_anomaly_rows": int(anomaly_points.shape[0]),
        "detected_anomaly_rows": int(detected_mask.sum()),
        "missed_anomaly_rows": int((~detected_mask).sum()),
        "false_positive_rows": int(((scored["severity_rank"] > 0) & ~scored["is_injected_anomaly"]).sum()),
        "detection_rate": float(detected_mask.mean()) if not anomaly_points.empty else 0.0,
        "scenario_summaries": scenario_summary.to_dict(orient="records"),
    }
    write_json(paths["synthetic_evaluation_path"], summary)
    LOGGER.info("Saved synthetic anomaly evaluation to %s", paths["synthetic_evaluation_path"])
    return {
        "synthetic_anomalies_path": paths["synthetic_anomalies_path"],
        "synthetic_detection_path": paths["synthetic_detection_path"],
        "synthetic_evaluation_path": paths["synthetic_evaluation_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score real and synthetic anomalies for the Liu-style paper pipeline.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="Paper-method output directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute anomaly outputs even if they exist.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, BBox, PaperMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    if paper_config.output_dir != output_dir:
        paper_config = PaperMethodConfig(**{**paper_config.__dict__, "output_dir": output_dir})
    bbox = config.bbox if config else BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    return output_dir, bbox, paper_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    output_dir, bbox, config = _resolve_runtime_config(args)
    build_real_anomaly_scores(output_dir=output_dir, bbox=bbox, config=config, device_name=args.device, overwrite=args.overwrite)
    evaluate_synthetic_anomalies(output_dir=output_dir, bbox=bbox, config=config, device_name=args.device, overwrite=args.overwrite)
    return 0
