from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import (
    BBox,
    PaperMethodConfig,
    PaperMethodTuningConfig,
    PipelineConfig,
    load_pipeline_config,
)
from noaa_ais_prep.paper_clustering import cluster_and_save_trajectories
from noaa_ais_prep.paper_common import get_paper_output_paths
from noaa_ais_prep.paper_detection import (
    build_real_anomaly_scores,
    calibrate_detection_thresholds,
    evaluate_synthetic_anomalies,
)
from noaa_ais_prep.paper_dtw import compute_and_save_dtw_distances
from noaa_ais_prep.paper_method import prepare_paper_method_stage1
from noaa_ais_prep.paper_reporting import generate_paper_method_report_and_figures
from noaa_ais_prep.paper_sequences import extract_normal_trajectory_corpus
from noaa_ais_prep.paper_training import train_model
from noaa_ais_prep.utils import configure_logging, ensure_directory, read_json, write_json

LOGGER = logging.getLogger(__name__)

STAGE1_AND_DTW_KEYS = [
    "compressed_path",
    "summaries_path",
    "candidate_pairs_path",
    "stage1_summary_json_path",
    "dtw_distances_path",
    "dtw_stats_path",
]


def _serialize_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _serialize_value(inner) for key, inner in value.items()}
    if isinstance(value, list):
        return [_serialize_value(inner) for inner in value]
    return value


def serialize_dataclass(instance: Any) -> dict[str, Any]:
    return _serialize_value(asdict(instance))


def tuning_paths(output_root: Path) -> dict[str, Path]:
    return {
        "output_root": output_root,
        "baseline_snapshot_dir": output_root / "baseline_snapshot",
        "runs_dir": output_root / "runs",
        "leaderboard_csv": output_root / "leaderboard.csv",
        "leaderboard_json": output_root / "leaderboard.json",
        "comparison_report": output_root / "tuning_comparison.md",
    }


def validate_tuning_config(config: PaperMethodConfig) -> None:
    tuning = config.tuning
    if tuning.max_runs < 1:
        raise ValueError("paper_method.tuning.max_runs must be at least 1.")
    if tuning.stage_a_top_k < 1:
        raise ValueError("paper_method.tuning.stage_a_top_k must be at least 1.")
    if tuning.search_strategy != "staged_random":
        raise ValueError("Only paper_method.tuning.search_strategy='staged_random' is supported.")
    if tuning.selection_metric != "utility":
        raise ValueError("Only paper_method.tuning.selection_metric='utility' is supported.")

    search = tuning.search_space
    required_lists = {
        "dbscan_min_samples": search.dbscan_min_samples,
        "dbscan_eps_quantile": search.dbscan_eps_quantile,
        "dbscan_eps_fallback_quantile": search.dbscan_eps_fallback_quantile,
        "d_model": search.d_model,
        "nhead": search.nhead,
        "num_encoder_layers": search.num_encoder_layers,
        "dim_feedforward": search.dim_feedforward,
        "dropout": search.dropout,
        "learning_rate": search.learning_rate,
        "weight_decay": search.weight_decay,
        "early_stopping_patience": search.early_stopping_patience,
    }
    for name, values in required_lists.items():
        if not values:
            raise ValueError(f"paper_method.tuning.search_space.{name} must not be empty.")

    invalid_pairs = [(d_model, nhead) for d_model in search.d_model for nhead in search.nhead if d_model % nhead != 0]
    if invalid_pairs:
        raise ValueError(
            "All d_model/nhead combinations must be divisible. "
            f"Invalid combinations: {invalid_pairs[:5]}"
        )


def freeze_baseline_outputs(official_output_dir: Path, output_root: Path, overwrite: bool = False) -> Path:
    paths = tuning_paths(output_root)
    baseline_snapshot_dir = paths["baseline_snapshot_dir"]
    if not official_output_dir.exists():
        raise FileNotFoundError(f"Baseline paper_method directory not found: {official_output_dir}")
    if baseline_snapshot_dir.exists() and not overwrite:
        return baseline_snapshot_dir
    if baseline_snapshot_dir.exists():
        shutil.rmtree(baseline_snapshot_dir)
    ensure_directory(baseline_snapshot_dir.parent)
    shutil.copytree(official_output_dir, baseline_snapshot_dir)
    return baseline_snapshot_dir


def copy_shared_artifacts(baseline_snapshot_dir: Path, run_output_dir: Path) -> None:
    baseline_paths = get_paper_output_paths(baseline_snapshot_dir)
    run_paths = get_paper_output_paths(run_output_dir)
    ensure_directory(run_output_dir)
    for key in STAGE1_AND_DTW_KEYS:
        source = baseline_paths[key]
        destination = run_paths[key]
        ensure_directory(destination.parent)
        if not source.exists():
            raise FileNotFoundError(f"Required baseline artifact missing: {source}")
        shutil.copy2(source, destination)


def _cluster_search_configs(config: PaperMethodConfig) -> list[dict[str, Any]]:
    search = config.tuning.search_space
    configs = [
        {
            "dbscan_min_samples": min_samples,
            "dbscan_eps_quantile": eps_quantile,
            "dbscan_eps_fallback_quantile": eps_fallback_quantile,
        }
        for min_samples, eps_quantile, eps_fallback_quantile in itertools.product(
            search.dbscan_min_samples,
            search.dbscan_eps_quantile,
            search.dbscan_eps_fallback_quantile,
        )
    ]
    baseline_values = {
        "dbscan_min_samples": config.dbscan_min_samples,
        "dbscan_eps_quantile": config.dbscan_eps_quantile,
        "dbscan_eps_fallback_quantile": config.dbscan_eps_fallback_quantile,
    }
    if baseline_values not in configs:
        configs.insert(0, baseline_values)
    return configs


def _training_search_configs(config: PaperMethodConfig) -> list[dict[str, Any]]:
    search = config.tuning.search_space
    batch_sizes_gpu = search.batch_size_gpu or [config.batch_size_gpu]
    configs = [
        {
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "dim_feedforward": dim_feedforward,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "early_stopping_patience": early_stopping_patience,
            "batch_size_gpu": batch_size_gpu,
        }
        for d_model, nhead, num_encoder_layers, dim_feedforward, dropout, learning_rate, weight_decay, early_stopping_patience, batch_size_gpu in itertools.product(
            search.d_model,
            search.nhead,
            search.num_encoder_layers,
            search.dim_feedforward,
            search.dropout,
            search.learning_rate,
            search.weight_decay,
            search.early_stopping_patience,
            batch_sizes_gpu,
        )
    ]
    baseline_values = {
        "d_model": config.d_model,
        "nhead": config.nhead,
        "num_encoder_layers": config.num_encoder_layers,
        "dim_feedforward": config.dim_feedforward,
        "dropout": config.dropout,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "early_stopping_patience": config.early_stopping_patience,
        "batch_size_gpu": config.batch_size_gpu,
    }
    if baseline_values not in configs:
        configs.insert(0, baseline_values)
    return configs


def _baseline_cluster_overrides(config: PaperMethodConfig) -> dict[str, Any]:
    return {
        "dbscan_min_samples": config.dbscan_min_samples,
        "dbscan_eps_quantile": config.dbscan_eps_quantile,
        "dbscan_eps_fallback_quantile": config.dbscan_eps_fallback_quantile,
    }


def _select_stage_a_cluster_records(
    stage_a_records: list[dict[str, Any]],
    config: PaperMethodConfig,
) -> list[dict[str, Any]]:
    selected = stage_a_records[: min(config.tuning.stage_a_top_k, len(stage_a_records))]
    baseline_overrides = _baseline_cluster_overrides(config)
    if any(
        all(record.get(key) == value for key, value in baseline_overrides.items())
        for record in selected
    ):
        return selected
    baseline_record = next(
        (
            record
            for record in stage_a_records
            if all(record.get(key) == value for key, value in baseline_overrides.items())
        ),
        None,
    )
    if baseline_record is not None:
        selected.append(baseline_record)
    return selected


def _apply_overrides(config: PaperMethodConfig, output_dir: Path, overrides: dict[str, Any]) -> PaperMethodConfig:
    return replace(config, output_dir=output_dir, **overrides)


def _load_cluster_summary(output_dir: Path) -> dict[str, Any]:
    return read_json(get_paper_output_paths(output_dir)["cluster_summary_path"])


def _summarize_real_scores(output_dir: Path) -> dict[str, Any]:
    frame = pd.read_parquet(get_paper_output_paths(output_dir)["real_scores_path"])
    return {
        "rows": int(frame.shape[0]),
        "mean_position_error_m": float(frame["position_error_m"].mean()),
        "max_position_error_m": float(frame["position_error_m"].max()),
        "mean_course_error_deg": float(frame["course_error_deg"].mean()),
        "max_course_error_deg": float(frame["course_error_deg"].max()),
        "mean_speed_error_knots": float(frame["speed_error_knots"].mean()),
        "max_speed_error_knots": float(frame["speed_error_knots"].max()),
        "alert_rows": int(frame["anomaly_status"].eq("alert").sum()),
        "warning_rows": int(frame["anomaly_status"].eq("warning").sum()),
        "no_warning_rows": int(frame["anomaly_status"].eq("no_warning").sum()),
    }


def _synthetic_false_positive_rate(summary: dict[str, Any]) -> float:
    normal_rows = max(int(summary["total_rows"]) - int(summary["total_anomaly_rows"]), 1)
    return float(summary["false_positive_rows"]) / float(normal_rows)


def _utility_score(summary: dict[str, Any]) -> float:
    false_positive_rate = _synthetic_false_positive_rate(summary)
    return float(summary["detection_rate"]) - 0.5 * false_positive_rate


def _write_run_report(manifest: dict[str, Any], output_dir: Path) -> None:
    paths = get_paper_output_paths(output_dir)
    lines = [
        "# Tuning Run Report",
        "",
        f"- Run ID: {manifest['run_id']}",
        f"- Status: {manifest['status']}",
        f"- Utility: {manifest.get('utility', 0.0):.6f}",
        f"- False positive rate: {manifest.get('false_positive_rate', 0.0):.6f}",
        "",
        "## Calibrated Thresholds",
        "",
    ]
    for key, value in manifest.get("calibrated_thresholds", {}).items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Clustering",
            "",
            f"- Cluster count: {manifest.get('cluster_summary', {}).get('cluster_count', 0)}",
            f"- Clustered fraction: {manifest.get('cluster_summary', {}).get('clustered_fraction', 0.0):.4f}",
            "",
            "## Training",
            "",
            f"- Best epoch: {manifest.get('training_summary', {}).get('best_epoch', -1)}",
            f"- Best validation loss: {manifest.get('training_summary', {}).get('best_val_loss', 0.0):.8f}",
            "",
            "## Synthetic",
            "",
            f"- Detection rate: {manifest.get('synthetic_summary', {}).get('detection_rate', 0.0):.4f}",
            f"- False positive rows: {manifest.get('synthetic_summary', {}).get('false_positive_rows', 0)}",
            "",
            "## Real Held-Out",
            "",
            f"- Mean position error (m): {manifest.get('real_summary', {}).get('mean_position_error_m', 0.0):.4f}",
            f"- Mean course error (deg): {manifest.get('real_summary', {}).get('mean_course_error_deg', 0.0):.4f}",
            f"- Mean speed error (kn): {manifest.get('real_summary', {}).get('mean_speed_error_knots', 0.0):.4f}",
        ]
    )
    paths["tuning_run_report_path"].write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_stage_a_clustering_search(
    baseline_snapshot_dir: Path,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    output_root = config.paper_method.tuning.output_root
    stage_a_dir = tuning_paths(output_root)["runs_dir"] / "stage_a"
    ensure_directory(stage_a_dir)
    records: list[dict[str, Any]] = []

    for index, cluster_overrides in enumerate(_cluster_search_configs(config.paper_method), start=1):
        run_id = f"stage_a_cluster_{index:03d}"
        run_output_dir = stage_a_dir / run_id
        if run_output_dir.exists():
            shutil.rmtree(run_output_dir)
        copy_shared_artifacts(baseline_snapshot_dir=baseline_snapshot_dir, run_output_dir=run_output_dir)
        run_config = _apply_overrides(config.paper_method, output_dir=run_output_dir, overrides=cluster_overrides)
        cluster_and_save_trajectories(output_dir=run_output_dir, config=run_config, overwrite=True)
        summary = _load_cluster_summary(run_output_dir)
        records.append(
            {
                "run_id": run_id,
                "output_dir": str(run_output_dir),
                **cluster_overrides,
                "cluster_count": int(summary["cluster_count"]),
                "clustered_fraction": float(summary["clustered_fraction"]),
                "largest_cluster_size": int(summary["largest_cluster_size"]),
            }
        )
    return sorted(
        records,
        key=lambda row: (
            row["clustered_fraction"],
            row["cluster_count"],
            row["largest_cluster_size"],
        ),
        reverse=True,
    )


def _sample_stage_b_candidates(config: PaperMethodConfig) -> list[dict[str, Any]]:
    candidates = _training_search_configs(config)
    baseline_candidate = candidates[0]
    remainder = candidates[1:]
    rng = np.random.default_rng(config.tuning.random_seed)
    if remainder:
        order = rng.permutation(len(remainder))
        remainder = [remainder[index] for index in order]
    selected = [baseline_candidate]
    for candidate in remainder:
        if len(selected) >= config.tuning.max_runs:
            break
        selected.append(candidate)
    return selected[: config.tuning.max_runs]


def _run_single_tuning_configuration(
    run_id: str,
    run_output_dir: Path,
    pipeline_config: PipelineConfig,
    baseline_snapshot_dir: Path,
    cluster_overrides: dict[str, Any],
    training_overrides: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    paper_config = pipeline_config.paper_method
    paths = get_paper_output_paths(run_output_dir)
    if run_output_dir.exists():
        shutil.rmtree(run_output_dir)
    copy_shared_artifacts(baseline_snapshot_dir=baseline_snapshot_dir, run_output_dir=run_output_dir)
    merged_overrides = {**cluster_overrides, **training_overrides}
    run_config = _apply_overrides(paper_config, output_dir=run_output_dir, overrides=merged_overrides)

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "status": "running",
        "output_dir": str(run_output_dir),
        "config": serialize_dataclass(run_config),
        "cluster_overrides": cluster_overrides,
        "training_overrides": training_overrides,
    }
    try:
        cluster_and_save_trajectories(output_dir=run_output_dir, config=run_config, overwrite=True)
        extract_normal_trajectory_corpus(
            processed_dir=pipeline_config.paths.processed_dir,
            output_dir=run_output_dir,
            train_fraction=pipeline_config.processing.train_fraction,
            sequence_length=pipeline_config.processing.sequence_length,
            validation_fraction=run_config.transformer_validation_fraction,
            random_seed=run_config.normal_only_split_seed,
            overwrite=True,
        )
        train_model(output_dir=run_output_dir, config=run_config, device_name=device, overwrite=True)
        thresholds = calibrate_detection_thresholds(
            output_dir=run_output_dir,
            bbox=pipeline_config.bbox,
            config=run_config,
            device_name=device,
            overwrite=True,
        )
        build_real_anomaly_scores(
            output_dir=run_output_dir,
            bbox=pipeline_config.bbox,
            config=run_config,
            device_name=device,
            overwrite=True,
            threshold_values=thresholds,
        )
        evaluate_synthetic_anomalies(
            output_dir=run_output_dir,
            bbox=pipeline_config.bbox,
            config=run_config,
            device_name=device,
            overwrite=True,
            threshold_values=thresholds,
        )

        cluster_summary = _load_cluster_summary(run_output_dir)
        training_summary = read_json(paths["training_history_path"])
        synthetic_summary = read_json(paths["synthetic_evaluation_path"])
        real_summary = _summarize_real_scores(run_output_dir)
        false_positive_rate = _synthetic_false_positive_rate(synthetic_summary)
        utility = _utility_score(synthetic_summary)
        manifest.update(
            {
                "status": "completed",
                "cluster_summary": cluster_summary,
                "training_summary": training_summary,
                "calibrated_thresholds": thresholds,
                "synthetic_summary": synthetic_summary,
                "real_summary": real_summary,
                "false_positive_rate": false_positive_rate,
                "utility": utility,
            }
        )
    except Exception as exc:  # pragma: no cover - failure captured in manifest
        LOGGER.exception("Tuning run %s failed", run_id)
        manifest.update({"status": "failed", "error": str(exc)})

    write_json(paths["run_manifest_path"], manifest)
    _write_run_report(manifest=manifest, output_dir=run_output_dir)
    return manifest


def _eligible_runs(
    completed_runs: list[dict[str, Any]],
    baseline_clustered_fraction: float,
    baseline_utility: float,
    tuning: PaperMethodTuningConfig,
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for row in completed_runs:
        clustered_fraction = float(row["cluster_summary"]["clustered_fraction"])
        utility = float(row["utility"])
        if clustered_fraction >= baseline_clustered_fraction - tuning.clustering_degrade_tolerance:
            eligible.append(row)
            continue
        if utility >= baseline_utility + tuning.utility_improvement_margin:
            eligible.append(row)
    return eligible


def choose_winning_run(
    completed_runs: list[dict[str, Any]],
    baseline_manifest: dict[str, Any],
    tuning: PaperMethodTuningConfig,
) -> dict[str, Any]:
    baseline_clustered_fraction = float(baseline_manifest["cluster_summary"]["clustered_fraction"])
    baseline_utility = float(baseline_manifest["utility"])
    eligible = _eligible_runs(
        completed_runs=completed_runs,
        baseline_clustered_fraction=baseline_clustered_fraction,
        baseline_utility=baseline_utility,
        tuning=tuning,
    )
    if not eligible:
        raise ValueError("No eligible completed tuning runs were found.")
    return max(
        eligible,
        key=lambda row: (
            float(row["utility"]),
            -float(row["false_positive_rate"]),
            -float(row["training_summary"]["best_val_loss"]),
            -float(row["real_summary"]["mean_position_error_m"]),
            float(row["cluster_summary"]["clustered_fraction"]),
        ),
    )


def _leaderboard_row(manifest: dict[str, Any]) -> dict[str, Any]:
    row = {
        "run_id": manifest["run_id"],
        "status": manifest["status"],
        "output_dir": manifest["output_dir"],
    }
    if manifest["status"] == "completed":
        row.update(
            {
                "utility": manifest["utility"],
                "false_positive_rate": manifest["false_positive_rate"],
                "detection_rate": manifest["synthetic_summary"]["detection_rate"],
                "clustered_fraction": manifest["cluster_summary"]["clustered_fraction"],
                "cluster_count": manifest["cluster_summary"]["cluster_count"],
                "best_val_loss": manifest["training_summary"]["best_val_loss"],
                "mean_position_error_m": manifest["real_summary"]["mean_position_error_m"],
            }
        )
    else:
        row["error"] = manifest.get("error", "")
    return row


def write_leaderboards(manifests: list[dict[str, Any]], output_root: Path) -> None:
    rows = [_leaderboard_row(manifest) for manifest in manifests]
    frame = pd.DataFrame(rows)
    paths = tuning_paths(output_root)
    ensure_directory(paths["leaderboard_csv"].parent)
    frame.to_csv(paths["leaderboard_csv"], index=False)
    paths["leaderboard_json"].write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")


def build_baseline_manifest(baseline_snapshot_dir: Path) -> dict[str, Any]:
    paths = get_paper_output_paths(baseline_snapshot_dir)
    cluster_summary = read_json(paths["cluster_summary_path"])
    training_summary = read_json(paths["training_history_path"])
    synthetic_summary = read_json(paths["synthetic_evaluation_path"])
    thresholds = read_json(paths["calibrated_thresholds_path"]) if paths["calibrated_thresholds_path"].exists() else {}
    real_summary = _summarize_real_scores(baseline_snapshot_dir)
    manifest = {
        "run_id": "baseline",
        "status": "completed",
        "output_dir": str(baseline_snapshot_dir),
        "cluster_summary": cluster_summary,
        "training_summary": training_summary,
        "calibrated_thresholds": thresholds,
        "synthetic_summary": synthetic_summary,
        "real_summary": real_summary,
        "false_positive_rate": _synthetic_false_positive_rate(synthetic_summary),
        "utility": _utility_score(synthetic_summary),
    }
    return manifest


def write_comparison_report(
    baseline_manifest: dict[str, Any],
    winning_manifest: dict[str, Any],
    output_root: Path,
) -> Path:
    lines = [
        "# Tuning Comparison Report",
        "",
        "| Metric | Baseline | Winning run |",
        "| --- | ---: | ---: |",
        f"| Cluster count | {baseline_manifest['cluster_summary']['cluster_count']} | {winning_manifest['cluster_summary']['cluster_count']} |",
        f"| Clustered fraction | {baseline_manifest['cluster_summary']['clustered_fraction']:.4f} | {winning_manifest['cluster_summary']['clustered_fraction']:.4f} |",
        f"| Largest cluster size | {baseline_manifest['cluster_summary']['largest_cluster_size']} | {winning_manifest['cluster_summary']['largest_cluster_size']} |",
        f"| Best validation loss | {baseline_manifest['training_summary']['best_val_loss']:.8f} | {winning_manifest['training_summary']['best_val_loss']:.8f} |",
        f"| Mean position error (m) | {baseline_manifest['real_summary']['mean_position_error_m']:.4f} | {winning_manifest['real_summary']['mean_position_error_m']:.4f} |",
        f"| Max position error (m) | {baseline_manifest['real_summary']['max_position_error_m']:.4f} | {winning_manifest['real_summary']['max_position_error_m']:.4f} |",
        f"| Mean course error (deg) | {baseline_manifest['real_summary']['mean_course_error_deg']:.4f} | {winning_manifest['real_summary']['mean_course_error_deg']:.4f} |",
        f"| Mean speed error (kn) | {baseline_manifest['real_summary']['mean_speed_error_knots']:.4f} | {winning_manifest['real_summary']['mean_speed_error_knots']:.4f} |",
        f"| Synthetic detection rate | {baseline_manifest['synthetic_summary']['detection_rate']:.4f} | {winning_manifest['synthetic_summary']['detection_rate']:.4f} |",
        f"| Synthetic false-positive rate | {baseline_manifest['false_positive_rate']:.6f} | {winning_manifest['false_positive_rate']:.6f} |",
        f"| Utility | {baseline_manifest['utility']:.6f} | {winning_manifest['utility']:.6f} |",
        "",
        "## Thresholds",
        "",
        "| Threshold | Baseline | Winning run |",
        "| --- | ---: | ---: |",
    ]
    threshold_keys = [
        "position_warning_m",
        "position_alert_m",
        "course_error_threshold_deg",
        "speed_error_floor_knots",
        "speed_error_fraction",
    ]
    for key in threshold_keys:
        baseline_value = baseline_manifest.get("calibrated_thresholds", {}).get(key, "paper_default")
        winner_value = winning_manifest.get("calibrated_thresholds", {}).get(key, "paper_default")
        lines.append(f"| {key} | {baseline_value} | {winner_value} |")

    lines.extend(
        [
            "",
            "## Per-Scenario Detection",
            "",
            "| Scenario | Baseline detected | Winner detected | Baseline false positives | Winner false positives |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    baseline_scenarios = {row["scenario_type"]: row for row in baseline_manifest["synthetic_summary"]["scenario_summaries"]}
    winner_scenarios = {row["scenario_type"]: row for row in winning_manifest["synthetic_summary"]["scenario_summaries"]}
    for scenario_type in sorted(set(baseline_scenarios) | set(winner_scenarios)):
        baseline_row = baseline_scenarios.get(scenario_type, {})
        winner_row = winner_scenarios.get(scenario_type, {})
        lines.append(
            f"| {scenario_type} | {baseline_row.get('detected_anomaly_rows', 0)} | "
            f"{winner_row.get('detected_anomaly_rows', 0)} | "
            f"{baseline_row.get('false_positive_rows', 0)} | {winner_row.get('false_positive_rows', 0)} |"
        )

    report_path = tuning_paths(output_root)["comparison_report"]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def promote_winning_run(
    pipeline_config: PipelineConfig,
    winner_manifest: dict[str, Any],
    device: str,
) -> None:
    official_output_dir = pipeline_config.paper_method.output_dir
    winner_cluster_overrides = winner_manifest["cluster_overrides"]
    winner_training_overrides = winner_manifest["training_overrides"]
    merged_overrides = {**winner_cluster_overrides, **winner_training_overrides}
    promotion_config = _apply_overrides(
        pipeline_config.paper_method,
        output_dir=official_output_dir,
        overrides=merged_overrides,
    )

    prepare_paper_method_stage1(
        trajectories_path=pipeline_config.paths.processed_dir / "trajectories_clean.parquet",
        output_dir=official_output_dir,
        bbox=pipeline_config.bbox,
        config=promotion_config,
        overwrite=True,
    )
    compute_and_save_dtw_distances(
        output_dir=official_output_dir,
        bbox=pipeline_config.bbox,
        config=promotion_config,
        overwrite=True,
    )
    cluster_and_save_trajectories(output_dir=official_output_dir, config=promotion_config, overwrite=True)
    extract_normal_trajectory_corpus(
        processed_dir=pipeline_config.paths.processed_dir,
        output_dir=official_output_dir,
        train_fraction=pipeline_config.processing.train_fraction,
        sequence_length=pipeline_config.processing.sequence_length,
        validation_fraction=promotion_config.transformer_validation_fraction,
        random_seed=promotion_config.normal_only_split_seed,
        overwrite=True,
    )
    train_model(output_dir=official_output_dir, config=promotion_config, device_name=device, overwrite=True)
    thresholds = calibrate_detection_thresholds(
        output_dir=official_output_dir,
        bbox=pipeline_config.bbox,
        config=promotion_config,
        device_name=device,
        overwrite=True,
    )
    build_real_anomaly_scores(
        output_dir=official_output_dir,
        bbox=pipeline_config.bbox,
        config=promotion_config,
        device_name=device,
        overwrite=True,
        threshold_values=thresholds,
    )
    evaluate_synthetic_anomalies(
        output_dir=official_output_dir,
        bbox=pipeline_config.bbox,
        config=promotion_config,
        device_name=device,
        overwrite=True,
        threshold_values=thresholds,
    )
    generate_paper_method_report_and_figures(
        processed_dir=pipeline_config.paths.processed_dir,
        paper_output_dir=official_output_dir,
        figures_dir=pipeline_config.paths.figures_dir,
        bbox=pipeline_config.bbox,
    )


def tune_paper_method(
    config: PipelineConfig,
    device: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    validate_tuning_config(config.paper_method)
    paths = tuning_paths(config.paper_method.tuning.output_root)
    ensure_directory(paths["runs_dir"])
    baseline_snapshot_dir = freeze_baseline_outputs(
        official_output_dir=config.paper_method.output_dir,
        output_root=config.paper_method.tuning.output_root,
        overwrite=overwrite,
    )
    baseline_manifest = build_baseline_manifest(baseline_snapshot_dir=baseline_snapshot_dir)

    stage_a_records = run_stage_a_clustering_search(baseline_snapshot_dir=baseline_snapshot_dir, config=config)
    top_cluster_records = _select_stage_a_cluster_records(stage_a_records, config.paper_method)
    stage_b_training_configs = _sample_stage_b_candidates(config.paper_method)

    manifests: list[dict[str, Any]] = []
    for index, training_overrides in enumerate(stage_b_training_configs, start=1):
        cluster_record = top_cluster_records[(index - 1) % len(top_cluster_records)]
        cluster_overrides = {
            "dbscan_min_samples": cluster_record["dbscan_min_samples"],
            "dbscan_eps_quantile": cluster_record["dbscan_eps_quantile"],
            "dbscan_eps_fallback_quantile": cluster_record["dbscan_eps_fallback_quantile"],
        }
        run_id = f"run_{index:03d}"
        run_output_dir = paths["runs_dir"] / run_id
        manifests.append(
            _run_single_tuning_configuration(
                run_id=run_id,
                run_output_dir=run_output_dir,
                pipeline_config=config,
                baseline_snapshot_dir=baseline_snapshot_dir,
                cluster_overrides=cluster_overrides,
                training_overrides=training_overrides,
                device=device,
            )
        )

    write_leaderboards(manifests=manifests, output_root=config.paper_method.tuning.output_root)
    completed = [manifest for manifest in manifests if manifest["status"] == "completed"]
    winner_manifest = choose_winning_run(
        completed_runs=completed,
        baseline_manifest=baseline_manifest,
        tuning=config.paper_method.tuning,
    )
    write_comparison_report(
        baseline_manifest=baseline_manifest,
        winning_manifest=winner_manifest,
        output_root=config.paper_method.tuning.output_root,
    )
    promote_winning_run(pipeline_config=config, winner_manifest=winner_manifest, device=device)
    return {
        "baseline_manifest": baseline_manifest,
        "winner_manifest": winner_manifest,
        "leaderboard_csv": paths["leaderboard_csv"],
        "leaderboard_json": paths["leaderboard_json"],
        "comparison_report": paths["comparison_report"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run staged paper-faithful tuning for the Liu-style pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Training/inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild baseline snapshot and tuning runs.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    pipeline_config = load_pipeline_config(args.config)
    tune_paper_method(config=pipeline_config, device=args.device, overwrite=args.overwrite)
    return 0
