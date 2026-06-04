from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PipelineConfig, VaeMethodConfig, load_pipeline_config
from noaa_ais_prep.paper_detection import inject_anomaly_into_trajectory
from noaa_ais_prep.paper_training import _import_torch
from noaa_ais_prep.utils import configure_logging, read_json, write_json
from noaa_ais_prep.vae_common import (
    SCENARIO_TYPES,
    get_vae_output_paths,
    kl_divergence,
    reconstruction_components,
    scenario_summaries,
    score_summary,
    validate_vae_config,
)
from noaa_ais_prep.vae_training import load_trained_beta_vae, reconstruction_weights
from noaa_ais_prep.vae_windows import write_window_array_and_index

LOGGER = logging.getLogger(__name__)


def synthetic_duration_bounds(config: VaeMethodConfig) -> tuple[int, int]:
    window_size = max(int(config.window_length_minutes), 1)
    min_duration = max(3, int(np.ceil(window_size * float(config.synthetic_duration_fraction_min))))
    max_duration = max(min_duration, int(np.ceil(window_size * float(config.synthetic_duration_fraction_max))))
    max_duration = min(max_duration, window_size - 1 if window_size > 3 else window_size)
    min_duration = min(min_duration, max_duration)
    return min_duration, max_duration


def _load_window_array(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r")


def _predict_windows(
    output_dir: Path,
    config: VaeMethodConfig,
    array_path: Path,
    device_name: str = "auto",
    model_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    torch, _, _, _ = _import_torch()
    model, device, _ = load_trained_beta_vae(
        output_dir=output_dir,
        config=config,
        device_name=device_name,
        model_path=model_path,
    )
    windows = _load_window_array(array_path)
    batch_size = int(config.batch_size_gpu if device.type == "cuda" else config.batch_size_cpu)
    reconstructed_parts: list[np.ndarray] = []
    mu_parts: list[np.ndarray] = []
    logvar_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, windows.shape[0], batch_size):
            batch = torch.from_numpy(np.asarray(windows[start : start + batch_size], dtype=np.float32).copy()).to(
                device=device,
                dtype=torch.float32,
            )
            reconstructed, mu, logvar = model(batch)
            reconstructed_parts.append(reconstructed.detach().cpu().numpy())
            mu_parts.append(mu.detach().cpu().numpy())
            logvar_parts.append(logvar.detach().cpu().numpy())
    if not reconstructed_parts:
        return (
            np.empty_like(np.asarray(windows)),
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.float32),
        )
    return (
        np.concatenate(reconstructed_parts, axis=0),
        np.concatenate(mu_parts, axis=0),
        np.concatenate(logvar_parts, axis=0),
    )


def encode_windows(
    output_dir: Path,
    config: VaeMethodConfig,
    array_path: Path,
    device_name: str = "auto",
    model_path: Path | None = None,
) -> np.ndarray:
    _, mu, _ = _predict_windows(
        output_dir=output_dir,
        config=config,
        array_path=array_path,
        device_name=device_name,
        model_path=model_path,
    )
    return mu


def score_windows(
    output_dir: Path,
    config: VaeMethodConfig,
    array_path: Path,
    index_path: Path,
    device_name: str = "auto",
    model_path: Path | None = None,
) -> pd.DataFrame:
    paths = get_vae_output_paths(output_dir)
    stats_payload = read_json(paths["normalization_stats_path"])
    stats = stats_payload["stats"]
    actual = np.asarray(_load_window_array(array_path), dtype=np.float32)
    reconstructed, mu, logvar = _predict_windows(
        output_dir=output_dir,
        config=config,
        array_path=array_path,
        device_name=device_name,
        model_path=model_path,
    )
    weights = reconstruction_weights(config).reshape(1, 1, -1)
    reconstruction_error_norm = ((actual - reconstructed) ** 2 * weights).mean(axis=(1, 2))
    kl_values = kl_divergence(mu=mu, logvar=logvar)
    components = reconstruction_components(
        actual=actual,
        reconstructed=reconstructed,
        stats=stats,
        feature_columns=config.feature_columns,
    )
    index = pd.read_parquet(index_path).reset_index(drop=True)
    scored = pd.concat([index, components], axis=1)
    scored["reconstruction_error_norm"] = reconstruction_error_norm
    scored["kl_divergence"] = kl_values
    scored["vae_score"] = scored["reconstruction_error_norm"].to_numpy(dtype=float) + 0.1 * scored[
        "kl_divergence"
    ].to_numpy(dtype=float)
    return scored


def calibrate_vae_threshold(clean_val_scores: pd.DataFrame, config: VaeMethodConfig) -> dict[str, float]:
    if clean_val_scores.empty:
        threshold = 0.0
    else:
        threshold = float(np.quantile(clean_val_scores["vae_score"].to_numpy(dtype=float), config.threshold_quantile))
    return {
        "threshold_quantile": float(config.threshold_quantile),
        "vae_score_threshold": threshold,
    }


def _build_synthetic_split(
    source_frame: pd.DataFrame,
    bbox: BBox,
    config: VaeMethodConfig,
    split_name: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(config.synthetic_seed + (0 if split_name == "val" else 1000))
    synthetic_groups: list[pd.DataFrame] = []
    duration_bounds = synthetic_duration_bounds(config)
    trajectory_ids = source_frame["trajectory_id"].drop_duplicates().astype(str).tolist()
    for index, trajectory_id in enumerate(trajectory_ids):
        scenario_type = SCENARIO_TYPES[index % len(SCENARIO_TYPES)]
        group = source_frame.loc[source_frame["trajectory_id"].astype(str).eq(trajectory_id)].copy()
        synthetic_groups.append(
            inject_anomaly_into_trajectory(
                trajectory=group,
                bbox=bbox,
                rng=rng,
                scenario_type=scenario_type,
                sequence_length=config.window_length_minutes,
                duration_bounds=duration_bounds,
            )
        )
    return pd.concat(synthetic_groups, ignore_index=True) if synthetic_groups else source_frame.iloc[0:0].copy()


def build_synthetic_vae_windows(
    processed_dir: Path,
    output_dir: Path,
    bbox: BBox,
    config: VaeMethodConfig,
    split_name: str,
    overwrite: bool = False,
) -> dict[str, Path]:
    paths = get_vae_output_paths(output_dir)
    stats_payload = read_json(paths["normalization_stats_path"])
    stats = stats_payload["stats"]
    if split_name == "val":
        anomalies_path = paths["synthetic_val_anomalies_path"]
        windows_path = paths["synthetic_val_windows_path"]
        index_path = paths["synthetic_val_index_path"]
        split_mmsi = set(pd.read_csv(paths["split_path"]).loc[lambda frame: frame["split"].eq("val"), "MMSI"].astype(int))
        source_frame = pd.read_parquet(processed_dir / "train_trajectories.parquet")
        source_frame = source_frame.loc[source_frame["MMSI"].astype(int).isin(split_mmsi)].copy()
    elif split_name == "test":
        anomalies_path = paths["synthetic_test_anomalies_path"]
        windows_path = paths["synthetic_test_windows_path"]
        index_path = paths["synthetic_test_index_path"]
        source_frame = pd.read_parquet(processed_dir / "test_trajectories.parquet")
    else:
        raise ValueError("split_name must be 'val' or 'test'.")

    if anomalies_path.exists() and windows_path.exists() and index_path.exists() and not overwrite:
        return {"anomalies_path": anomalies_path, "windows_path": windows_path, "index_path": index_path}

    synthetic = _build_synthetic_split(source_frame=source_frame, bbox=bbox, config=config, split_name=split_name)
    synthetic.to_parquet(anomalies_path, index=False)
    write_window_array_and_index(
        frame=synthetic,
        bbox=bbox,
        stats=stats,
        config=config,
        array_path=windows_path,
        index_path=index_path,
        source_split=f"synthetic_{split_name}",
        overwrite=overwrite,
    )
    return {"anomalies_path": anomalies_path, "windows_path": windows_path, "index_path": index_path}


def evaluate_validation_candidate(
    processed_dir: Path,
    output_dir: Path,
    bbox: BBox,
    config: VaeMethodConfig,
    model_path: Path,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    paths = get_vae_output_paths(output_dir)
    clean_val_scores = score_windows(
        output_dir=output_dir,
        config=config,
        array_path=paths["val_windows_path"],
        index_path=paths["val_index_path"],
        device_name=device_name,
        model_path=model_path,
    )
    threshold_payload = calibrate_vae_threshold(clean_val_scores, config=config)
    build_synthetic_vae_windows(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        split_name="val",
        overwrite=overwrite,
    )
    synthetic_scores = score_windows(
        output_dir=output_dir,
        config=config,
        array_path=paths["synthetic_val_windows_path"],
        index_path=paths["synthetic_val_index_path"],
        device_name=device_name,
        model_path=model_path,
    )
    threshold = threshold_payload["vae_score_threshold"]
    summary = score_summary(
        synthetic_scores,
        threshold=threshold,
        window_stride_minutes=config.window_stride_minutes,
    )
    summary["threshold"] = threshold
    return summary


def detect_vae_anomalies(
    processed_dir: Path,
    output_dir: Path,
    bbox: BBox,
    config: VaeMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, Path]:
    validate_vae_config(config)
    paths = get_vae_output_paths(output_dir)
    if (
        paths["clean_test_scores_path"].exists()
        and paths["synthetic_test_evaluation_path"].exists()
        and paths["thresholds_path"].exists()
        and not overwrite
    ):
        LOGGER.info("Using existing VAE detection artifacts in %s", output_dir)
        return {"synthetic_test_evaluation_path": paths["synthetic_test_evaluation_path"]}

    clean_val_scores = score_windows(
        output_dir=output_dir,
        config=config,
        array_path=paths["val_windows_path"],
        index_path=paths["val_index_path"],
        device_name=device_name,
    )
    clean_val_scores.to_parquet(paths["clean_val_scores_path"], index=False)
    thresholds = calibrate_vae_threshold(clean_val_scores, config=config)
    threshold = thresholds["vae_score_threshold"]
    write_json(paths["thresholds_path"], thresholds)

    clean_test_scores = score_windows(
        output_dir=output_dir,
        config=config,
        array_path=paths["test_windows_path"],
        index_path=paths["test_index_path"],
        device_name=device_name,
    )
    clean_test_scores["severity_rank"] = (clean_test_scores["vae_score"] >= threshold).astype(int)
    clean_test_scores.to_parquet(paths["clean_test_scores_path"], index=False)
    clean_test_scores.to_parquet(paths["real_scores_path"], index=False)

    manual_review = (
        clean_test_scores.assign(flagged=lambda frame: frame["severity_rank"] > 0)
        .groupby(["trajectory_id", "MMSI"], sort=False)
        .agg(
            flagged_windows=("flagged", "sum"),
            max_vae_score=("vae_score", "max"),
            mean_vae_score=("vae_score", "mean"),
            max_position_reconstruction_error_m=("max_position_reconstruction_error_m", "max"),
            first_window_start=("window_start_time", "min"),
            last_window_end=("window_end_time", "max"),
        )
        .reset_index()
        .sort_values(["flagged_windows", "max_vae_score"], ascending=[False, False], kind="stable")
        .head(50)
    )
    manual_review.to_parquet(paths["manual_review_path"], index=False)

    for split_name in ["val", "test"]:
        build_synthetic_vae_windows(
            processed_dir=processed_dir,
            output_dir=output_dir,
            bbox=bbox,
            config=config,
            split_name=split_name,
            overwrite=overwrite,
        )
        scores_path = paths["synthetic_val_scores_path"] if split_name == "val" else paths["synthetic_test_scores_path"]
        eval_path = paths["synthetic_val_evaluation_path"] if split_name == "val" else paths["synthetic_test_evaluation_path"]
        array_path = paths["synthetic_val_windows_path"] if split_name == "val" else paths["synthetic_test_windows_path"]
        index_path = paths["synthetic_val_index_path"] if split_name == "val" else paths["synthetic_test_index_path"]
        synthetic_scores = score_windows(
            output_dir=output_dir,
            config=config,
            array_path=array_path,
            index_path=index_path,
            device_name=device_name,
        )
        synthetic_scores["severity_rank"] = (synthetic_scores["vae_score"] >= threshold).astype(int)
        synthetic_scores.to_parquet(scores_path, index=False)
        summary = score_summary(
            synthetic_scores,
            threshold=threshold,
            window_stride_minutes=config.window_stride_minutes,
        )
        summary["scenario_summaries"] = scenario_summaries(
            synthetic_scores,
            threshold=threshold,
            window_stride_minutes=config.window_stride_minutes,
        )
        write_json(eval_path, summary)

    LOGGER.info("Saved VAE anomaly outputs to %s", output_dir)
    return {
        "clean_test_scores_path": paths["clean_test_scores_path"],
        "synthetic_test_evaluation_path": paths["synthetic_test_evaluation_path"],
        "manual_review_path": paths["manual_review_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score beta-VAE AIS anomalies.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Processed data directory.")
    parser.add_argument("--output-dir", type=Path, help="VAE output directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute detection outputs.")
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
    detect_vae_anomalies(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        device_name=args.device,
        overwrite=args.overwrite,
    )
    return 0
