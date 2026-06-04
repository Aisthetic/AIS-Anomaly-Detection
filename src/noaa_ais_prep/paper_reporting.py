from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox
from noaa_ais_prep.paper_common import SCENARIO_TYPES, get_paper_output_paths
from noaa_ais_prep.plotting import DEFAULT_TILE_ZOOM, _apply_bbox, _draw_basemap, _pad_bbox
from noaa_ais_prep.utils import ensure_directory, read_json

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGGER = logging.getLogger(__name__)


def _cluster_color_map(cluster_ids: list[str]) -> dict[str, tuple[float, float, float, float]]:
    unique = sorted(set(cluster_ids))
    cmap = plt.get_cmap("tab20", max(len(unique), 1))
    return {cluster_id: cmap(index % cmap.N) for index, cluster_id in enumerate(unique)}


def plot_cluster_routes(
    normal_trajectories: pd.DataFrame,
    clusters: pd.DataFrame,
    bbox: BBox,
    output_path: Path,
    tile_cache_dir: Path,
) -> None:
    merged = normal_trajectories.merge(clusters[["trajectory_id", "cluster_id"]], on="trajectory_id", how="left")
    cluster_ids = [cluster_id for cluster_id in merged["cluster_id"].dropna().astype(str).unique()]
    color_map = _cluster_color_map(cluster_ids)
    padded_bbox = _pad_bbox(bbox)

    fig, ax = plt.subplots(figsize=(11, 9))
    _draw_basemap(ax=ax, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=DEFAULT_TILE_ZOOM)
    for trajectory_id, group in merged.groupby("trajectory_id", sort=False):
        cluster_id = group["cluster_id"].iloc[0]
        if pd.isna(cluster_id):
            color = (0.7, 0.7, 0.7, 0.3)
        else:
            color = color_map[str(cluster_id)]
        ax.plot(group["LON"], group["LAT"], color=color, linewidth=0.7, alpha=0.45, zorder=3)
    ax.set_title("Normal trajectories colored by cluster")
    _apply_bbox(ax, padded_bbox)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_dtw_histogram(distances: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(distances["dtw_distance"].to_numpy(dtype=float), bins=60, color="#35608d", alpha=0.9)
    ax.set_title("Sparse DTW distance distribution")
    ax.set_xlabel("DTW distance")
    ax.set_ylabel("Pair count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _choose_cluster_medoids(clusters: pd.DataFrame, distances: pd.DataFrame, top_n: int = 12) -> list[str]:
    cluster_sizes = clusters.loc[~clusters["is_noise"]].groupby("cluster_id").size().sort_values(ascending=False).head(top_n)
    medoids: list[str] = []
    for cluster_id in cluster_sizes.index.astype(str):
        members = clusters.loc[clusters["cluster_id"].astype(str).eq(cluster_id), "trajectory_id"].astype(str).tolist()
        intra = distances.loc[
            distances["trajectory_id_left"].astype(str).isin(members)
            & distances["trajectory_id_right"].astype(str).isin(members)
        ]
        if intra.empty:
            medoids.append(members[0])
            continue
        mean_dist = intra.groupby("trajectory_id_left", sort=False)["dtw_distance"].mean()
        medoids.append(str(mean_dist.sort_values(kind="stable").index[0]))
    return medoids


def plot_cluster_medoids(
    normal_trajectories: pd.DataFrame,
    clusters: pd.DataFrame,
    distances: pd.DataFrame,
    bbox: BBox,
    output_path: Path,
    tile_cache_dir: Path,
) -> None:
    medoid_ids = _choose_cluster_medoids(clusters=clusters, distances=distances, top_n=12)
    if not medoid_ids:
        return

    subset = normal_trajectories.loc[normal_trajectories["trajectory_id"].astype(str).isin(medoid_ids)].copy()
    merged = subset.merge(clusters[["trajectory_id", "cluster_id"]], on="trajectory_id", how="left")
    color_map = _cluster_color_map([str(cluster_id) for cluster_id in merged["cluster_id"].dropna().unique()])
    padded_bbox = _pad_bbox(bbox)
    fig, ax = plt.subplots(figsize=(11, 9))
    _draw_basemap(ax=ax, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=DEFAULT_TILE_ZOOM)
    for trajectory_id, group in merged.groupby("trajectory_id", sort=False):
        cluster_id = str(group["cluster_id"].iloc[0])
        ax.plot(group["LON"], group["LAT"], color=color_map.get(cluster_id, "#444444"), linewidth=2.2, alpha=0.95, zorder=4)
    ax.set_title("Cluster medoid trajectories")
    _apply_bbox(ax, padded_bbox)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_training_curve(history: dict[str, Any], output_path: Path) -> None:
    rows = history.get("history", [])
    if not rows:
        return
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(frame["epoch"], frame["train_loss"], label="Train loss", linewidth=2)
    ax.plot(frame["epoch"], frame["val_loss"], label="Validation loss", linewidth=2)
    ax.set_title("Paper Transformer training history")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_synthetic_examples(
    synthetic_points: pd.DataFrame,
    synthetic_scores: pd.DataFrame,
    bbox: BBox,
    output_path: Path,
    tile_cache_dir: Path,
) -> None:
    selected: list[tuple[str, str]] = []
    for scenario_type in SCENARIO_TYPES:
        candidate = synthetic_points.loc[synthetic_points["scenario_type"].eq(scenario_type), "trajectory_id"].astype(str)
        if not candidate.empty:
            selected.append((scenario_type, str(candidate.iloc[0])))
    if not selected:
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.ravel()
    padded_bbox = _pad_bbox(bbox)
    for axis, (scenario_type, trajectory_id) in zip(axes, selected):
        _draw_basemap(axis, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=DEFAULT_TILE_ZOOM)
        _apply_bbox(axis, padded_bbox)
        points = synthetic_points.loc[synthetic_points["trajectory_id"].astype(str).eq(trajectory_id)]
        scores = synthetic_scores.loc[synthetic_scores["trajectory_id"].astype(str).eq(trajectory_id)]
        axis.plot(points["LON"], points["LAT"], color="#2b7bba", linewidth=1.6, zorder=3)
        anomaly_points = points.loc[points["is_injected_anomaly"]]
        if not anomaly_points.empty:
            axis.scatter(anomaly_points["LON"], anomaly_points["LAT"], color="#d7301f", s=16, zorder=4, label="Injected anomaly")
        flagged = scores.loc[scores["severity_rank"] > 0]
        if not flagged.empty:
            axis.scatter(flagged["actual_LON"], flagged["actual_LAT"], color="#ffb000", s=18, zorder=5, label="Detected")
        axis.set_title(scenario_type.replace("_", " ").title())
    for axis in axes[len(selected) :]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_real_review_maps(
    normal_test: pd.DataFrame,
    real_scores: pd.DataFrame,
    manual_review: pd.DataFrame,
    bbox: BBox,
    figures_dir: Path,
    tile_cache_dir: Path,
) -> list[Path]:
    output_paths: list[Path] = []
    padded_bbox = _pad_bbox(bbox)
    top20 = manual_review.head(20)
    for rank, row in enumerate(top20.itertuples(index=False), start=1):
        trajectory_id = str(row.trajectory_id)
        output_path = figures_dir / f"real_flagged_trajectory_{rank:02d}_{trajectory_id}.png"
        points = normal_test.loc[normal_test["trajectory_id"].astype(str).eq(trajectory_id)]
        scores = real_scores.loc[real_scores["trajectory_id"].astype(str).eq(trajectory_id)]
        fig, ax = plt.subplots(figsize=(8, 7))
        _draw_basemap(ax=ax, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=DEFAULT_TILE_ZOOM)
        _apply_bbox(ax, padded_bbox)
        ax.plot(points["LON"], points["LAT"], color="#24486a", linewidth=1.6, zorder=3, label="Actual trajectory")
        ax.scatter(scores["predicted_LON"], scores["predicted_LAT"], s=6, color="#66a61e", alpha=0.45, zorder=2, label="Predicted points")
        flagged = scores.loc[scores["severity_rank"] > 0]
        if not flagged.empty:
            ax.scatter(flagged["actual_LON"], flagged["actual_LAT"], s=22, color="#d7301f", zorder=5, label="Flagged points")
        ax.set_title(f"Real flagged trajectory {rank}: {trajectory_id}")
        ax.legend(loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
        output_paths.append(output_path)
    return output_paths


def write_paper_method_report(
    report_path: Path,
    stage1_summary: dict[str, Any],
    dtw_stats: dict[str, Any],
    cluster_summary: dict[str, Any],
    normalization_stats: dict[str, Any],
    training_history: dict[str, Any],
    calibrated_thresholds: dict[str, Any],
    synthetic_evaluation: dict[str, Any],
    manual_review: pd.DataFrame,
) -> None:
    lines = [
        "# Paper Method Report",
        "",
        "## Stage 1 Carryover",
        "",
        f"- Trajectories: {stage1_summary.get('num_trajectories', 0)}",
        f"- MDL feature points: {stage1_summary.get('num_mdl_feature_points', 0)}",
        f"- Candidate DTW pairs: {stage1_summary.get('num_candidate_pairs', 0)}",
        f"- Overall compression ratio: {stage1_summary.get('overall_compression_ratio', 0.0):.4f}",
        "",
        "## DTW Distance Summary",
        "",
        f"- Unique candidate pairs: {dtw_stats.get('num_unique_pairs', 0)}",
        f"- Sparse distance rows: {dtw_stats.get('num_sparse_rows', 0)}",
    ]
    for key, value in dtw_stats.get("dtw_distance_summary", {}).items():
        lines.append(f"- DTW {key}: {value:.6f}")

    lines.extend(
        [
            "",
            "## Clustering Summary",
            "",
            f"- Cluster count: {cluster_summary.get('cluster_count', 0)}",
            f"- Largest cluster size: {cluster_summary.get('largest_cluster_size', 0)}",
            f"- Clustered fraction: {cluster_summary.get('clustered_fraction', 0.0):.4f}",
            "",
            "| Type group | Trajectories | Clusters | Clustered fraction | Fallback used |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in cluster_summary.get("group_summaries", []):
        lines.append(
            f"| {row['trajectory_type_group']} | {row['num_trajectories']} | {row['cluster_count']} | "
            f"{row['clustered_fraction']:.4f} | {row['fallback_used']} |"
        )

    lines.extend(
        [
            "",
            "## Normal Corpus",
            "",
            f"- Sequence length: {normalization_stats.get('sequence_length', 0)}",
            f"- Train rows: {normalization_stats.get('train_rows', 0)}",
            f"- Validation rows: {normalization_stats.get('val_rows', 0)}",
            f"- Test rows: {normalization_stats.get('test_rows', 0)}",
            f"- Train MMSI: {normalization_stats.get('train_mmsi', 0)}",
            f"- Validation MMSI: {normalization_stats.get('val_mmsi', 0)}",
            f"- Test MMSI: {normalization_stats.get('test_mmsi', 0)}",
            "",
            "## Training",
            "",
            f"- Device: {training_history.get('device', 'unknown')}",
            f"- Epochs ran: {training_history.get('epochs_ran', 0)}",
            f"- Best epoch: {training_history.get('best_epoch', -1)}",
            f"- Best validation loss: {training_history.get('best_val_loss', 0.0):.8f}",
            "",
            "## Detection Thresholds",
            "",
            f"- Position warning (m): {calibrated_thresholds.get('position_warning_m', 'paper_default')}",
            f"- Position alert (m): {calibrated_thresholds.get('position_alert_m', 'paper_default')}",
            f"- Course threshold (deg): {calibrated_thresholds.get('course_error_threshold_deg', 'paper_default')}",
            f"- Speed floor (kn): {calibrated_thresholds.get('speed_error_floor_knots', 'paper_default')}",
            f"- Speed fraction: {calibrated_thresholds.get('speed_error_fraction', 'paper_default')}",
            "",
            "## Synthetic Evaluation",
            "",
            f"- Total anomaly rows: {synthetic_evaluation.get('total_anomaly_rows', 0)}",
            f"- Detected anomaly rows: {synthetic_evaluation.get('detected_anomaly_rows', 0)}",
            f"- Missed anomaly rows: {synthetic_evaluation.get('missed_anomaly_rows', 0)}",
            f"- False positive rows: {synthetic_evaluation.get('false_positive_rows', 0)}",
            f"- Detection rate: {synthetic_evaluation.get('detection_rate', 0.0):.4f}",
            "",
            "| Scenario | Rows | Anomaly rows | Detected anomaly rows | Missed anomaly rows | False positives |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in synthetic_evaluation.get("scenario_summaries", []):
        lines.append(
            f"| {row.get('scenario_type', 'unknown')} | {row.get('rows', 0)} | {row.get('anomaly_rows', 0)} | "
            f"{row.get('detected_anomaly_rows', 0)} | {row.get('missed_anomaly_rows', 0)} | {row.get('false_positive_rows', 0)} |"
        )

    lines.extend(
        [
            "",
            "## Real Review Candidates",
            "",
            "| Trajectory ID | MMSI | Max severity | Flagged points | Max position error (m) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in manual_review.head(10).itertuples(index=False):
        lines.append(
            f"| {row.trajectory_id} | {row.MMSI} | {row.max_severity_rank} | {row.flagged_points} | {row.max_position_error_m:.2f} |"
        )

    report_path.write_text("\n".join(lines), encoding="utf-8")


def generate_paper_method_report_and_figures(
    processed_dir: Path,
    paper_output_dir: Path,
    figures_dir: Path,
    bbox: BBox,
) -> dict[str, Path]:
    paper_paths = get_paper_output_paths(paper_output_dir)
    paper_figures_dir = figures_dir / "paper_method"
    ensure_directory(paper_figures_dir)
    tile_cache_dir = figures_dir / ".tile_cache"

    normal_trajectories = pd.read_parquet(paper_paths["normal_trajectories_path"])
    normal_test = pd.read_parquet(paper_paths["normal_test_path"])
    clusters = pd.read_parquet(paper_paths["clusters_path"])
    distances = pd.read_parquet(paper_paths["dtw_distances_path"])
    real_scores = pd.read_parquet(paper_paths["real_scores_path"])
    synthetic_points = pd.read_parquet(paper_paths["synthetic_anomalies_path"])
    synthetic_scores = pd.read_parquet(paper_paths["synthetic_detection_path"])
    manual_review = pd.read_parquet(paper_paths["manual_review_path"])

    cluster_routes_path = paper_figures_dir / "cluster_routes.png"
    cluster_medoids_path = paper_figures_dir / "cluster_medoids.png"
    dtw_hist_path = paper_figures_dir / "dtw_distance_histogram.png"
    training_curve_path = paper_figures_dir / "training_history.png"
    synthetic_examples_path = paper_figures_dir / "synthetic_examples.png"

    plot_cluster_routes(normal_trajectories, clusters, bbox=bbox, output_path=cluster_routes_path, tile_cache_dir=tile_cache_dir)
    plot_cluster_medoids(normal_trajectories, clusters, distances, bbox=bbox, output_path=cluster_medoids_path, tile_cache_dir=tile_cache_dir)
    plot_dtw_histogram(distances, output_path=dtw_hist_path)
    plot_training_curve(read_json(paper_paths["training_history_path"]), output_path=training_curve_path)
    plot_synthetic_examples(synthetic_points, synthetic_scores, bbox=bbox, output_path=synthetic_examples_path, tile_cache_dir=tile_cache_dir)
    real_review_paths = plot_real_review_maps(
        normal_test=normal_test,
        real_scores=real_scores,
        manual_review=manual_review,
        bbox=bbox,
        figures_dir=paper_figures_dir,
        tile_cache_dir=tile_cache_dir,
    )

    write_paper_method_report(
        report_path=paper_paths["report_path"],
        stage1_summary=read_json(paper_paths["stage1_summary_json_path"]),
        dtw_stats=read_json(paper_paths["dtw_stats_path"]),
        cluster_summary=read_json(paper_paths["cluster_summary_path"]),
        normalization_stats=read_json(paper_paths["normalization_stats_path"]),
        training_history=read_json(paper_paths["training_history_path"]),
        calibrated_thresholds=(
            read_json(paper_paths["calibrated_thresholds_path"])
            if paper_paths["calibrated_thresholds_path"].exists()
            else {}
        ),
        synthetic_evaluation=read_json(paper_paths["synthetic_evaluation_path"]),
        manual_review=manual_review,
    )
    LOGGER.info("Generated paper-method report and figures under %s", paper_figures_dir)
    return {
        "cluster_routes_path": cluster_routes_path,
        "cluster_medoids_path": cluster_medoids_path,
        "dtw_hist_path": dtw_hist_path,
        "training_curve_path": training_curve_path,
        "synthetic_examples_path": synthetic_examples_path,
        "report_path": paper_paths["report_path"],
        "real_review_dir": paper_figures_dir,
        "first_real_review_path": real_review_paths[0] if real_review_paths else paper_figures_dir,
    }
