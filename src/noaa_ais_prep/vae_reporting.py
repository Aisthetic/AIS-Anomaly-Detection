from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PipelineConfig, VaeMethodConfig, load_pipeline_config
from noaa_ais_prep.utils import configure_logging, ensure_directory, read_json
from noaa_ais_prep.vae_common import get_vae_output_paths

LOGGER = logging.getLogger(__name__)


def _pca_2d(values: np.ndarray) -> np.ndarray:
    if values.shape[0] == 0:
        return np.empty((0, 2), dtype=float)
    centered = values - values.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] == 1:
        return np.column_stack([centered @ vt[:1].T, np.zeros(values.shape[0])])
    return centered @ vt[:2].T


def plot_latent_pca(trajectory_embeddings: pd.DataFrame, clusters: pd.DataFrame, output_path: Path) -> None:
    latent_columns = [column for column in trajectory_embeddings.columns if column.startswith("z_")]
    merged = trajectory_embeddings.merge(clusters[["trajectory_id", "cluster_id", "is_noise"]], on="trajectory_id", how="left")
    coords = _pca_2d(merged[latent_columns].to_numpy(dtype=float))
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = merged["cluster_id"].fillna("noise").astype(str)
    for label in sorted(labels.unique()):
        mask = labels.eq(label).to_numpy()
        color = "#999999" if label == "noise" else None
        ax.scatter(coords[mask, 0], coords[mask, 1], s=8, alpha=0.65, label=label if label == "noise" else None, c=color)
    ax.set_title("Beta-VAE trajectory latent space")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    if labels.eq("noise").any():
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_score_histogram(clean_scores: pd.DataFrame, synthetic_scores: pd.DataFrame, threshold: float, output_path: Path) -> None:
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(clean_scores["vae_score"], bins=80, alpha=0.55, label="clean test", density=True)
    ax.hist(
        synthetic_scores.loc[synthetic_scores["is_anomaly_window"], "vae_score"],
        bins=80,
        alpha=0.55,
        label="synthetic anomaly windows",
        density=True,
    )
    ax.axvline(threshold, color="#d7301f", linewidth=2, label="q99 validation threshold")
    ax.set_title("Beta-VAE anomaly score distribution")
    ax.set_xlabel("VAE score")
    ax.set_ylabel("Density")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_scenario_bars(evaluation: dict[str, Any], output_path: Path) -> None:
    rows = evaluation.get("scenario_summaries", [])
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [row["scenario_type"] for row in rows]
    recalls = [row.get("recall", 0.0) for row in rows]
    ax.bar(labels, recalls, color="#2b8cbe")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall")
    ax.set_title("Synthetic anomaly recall by scenario")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_route_clusters(
    processed_dir: Path,
    clusters: pd.DataFrame,
    bbox: BBox,
    output_path: Path,
    max_trajectories: int = 800,
) -> None:
    trajectories = pd.read_parquet(processed_dir / "trajectories_clean.parquet")
    clustered_ids = clusters.loc[~clusters["is_noise"], "trajectory_id"].astype(str).drop_duplicates().head(max_trajectories)
    subset = trajectories.loc[trajectories["trajectory_id"].astype(str).isin(set(clustered_ids))].merge(
        clusters[["trajectory_id", "cluster_id"]],
        on="trajectory_id",
        how="left",
    )
    ensure_directory(output_path.parent)
    fig, ax = plt.subplots(figsize=(8, 8))
    for _, group in subset.groupby("trajectory_id", sort=False):
        ax.plot(group["LON"], group["LAT"], linewidth=0.45, alpha=0.35)
    ax.set_xlim(bbox.min_lon, bbox.max_lon)
    ax.set_ylim(bbox.min_lat, bbox.max_lat)
    ax.set_title("Routes represented by beta-VAE latent clusters")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_vae_report(
    report_path: Path,
    training_summary: dict[str, Any],
    cluster_summary: dict[str, Any],
    synthetic_evaluation: dict[str, Any],
    thresholds: dict[str, Any],
    liu_evaluation: dict[str, Any] | None,
    manual_review: pd.DataFrame,
) -> None:
    liu_detection_rate = liu_evaluation.get("detection_rate", 0.0) if liu_evaluation else 0.0
    liu_fpr = 0.0
    if liu_evaluation:
        normal_rows = max(int(liu_evaluation["total_rows"]) - int(liu_evaluation["total_anomaly_rows"]), 1)
        liu_fpr = float(liu_evaluation["false_positive_rows"]) / float(normal_rows)
    lines = [
        "# Beta-VAE Method Report",
        "",
        "## Model",
        "",
        f"- Selected run: {training_summary.get('selected_run_id', 'unknown')}",
        f"- Latent dimension: {training_summary.get('selected_latent_dim', 0)}",
        f"- Beta: {training_summary.get('selected_beta', 0.0)}",
        f"- Best validation loss: {training_summary.get('best_val_loss', 0.0):.8f}",
        f"- Window length: {training_summary.get('window_length_minutes', 0)} minutes",
        "",
        "## Latent Clustering",
        "",
        f"- Cluster count: {cluster_summary.get('cluster_count', 0)}",
        f"- Clustered fraction: {cluster_summary.get('clustered_fraction', 0.0):.4f}",
        f"- Largest cluster size: {cluster_summary.get('largest_cluster_size', 0)}",
        "",
        "## Threshold",
        "",
        f"- VAE score threshold: {thresholds.get('vae_score_threshold', 0.0):.8f}",
        f"- Threshold quantile: {thresholds.get('threshold_quantile', 0.0)}",
        "",
        "## Synthetic Test Evaluation",
        "",
        f"- AUROC: {synthetic_evaluation.get('auroc', 0.0):.4f}",
        f"- AUPRC: {synthetic_evaluation.get('auprc', 0.0):.4f}",
        f"- Precision: {synthetic_evaluation.get('precision', 0.0):.4f}",
        f"- Recall: {synthetic_evaluation.get('recall', 0.0):.4f}",
        f"- F1: {synthetic_evaluation.get('f1', 0.0):.4f}",
        f"- Recall at 3% FPR: {synthetic_evaluation.get('recall_at_3pct_fpr', 0.0):.4f}",
        f"- False-positive rate: {synthetic_evaluation.get('false_positive_rate', 0.0):.4f}",
        f"- False positives per vessel-hour: {synthetic_evaluation.get('false_positives_per_vessel_hour', 0.0):.4f}",
        "",
        "## Liu Baseline Comparison",
        "",
        f"- Tuned Liu detection rate: {liu_detection_rate:.4f}",
        f"- Tuned Liu false-positive rate: {liu_fpr:.4f}",
        f"- Beta-VAE recall at threshold: {synthetic_evaluation.get('recall', 0.0):.4f}",
        f"- Beta-VAE recall at 3% FPR: {synthetic_evaluation.get('recall_at_3pct_fpr', 0.0):.4f}",
        "",
        "## Per-Scenario Metrics",
        "",
        "| Scenario | AUROC | AUPRC | Precision | Recall | F1 | False-positive rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in synthetic_evaluation.get("scenario_summaries", []):
        lines.append(
            f"| {row.get('scenario_type', 'unknown')} | {row.get('auroc', 0.0):.4f} | "
            f"{row.get('auprc', 0.0):.4f} | {row.get('precision', 0.0):.4f} | "
            f"{row.get('recall', 0.0):.4f} | {row.get('f1', 0.0):.4f} | "
            f"{row.get('false_positive_rate', 0.0):.4f} |"
        )
    lines.extend(["", "## Real Review Candidates", "", "| Trajectory ID | MMSI | Flagged windows | Max VAE score |", "| --- | ---: | ---: | ---: |"])
    for _, row in manual_review.head(10).iterrows():
        lines.append(
            f"| {row['trajectory_id']} | {int(row['MMSI'])} | {int(row['flagged_windows'])} | {row['max_vae_score']:.6f} |"
        )
    ensure_directory(report_path.parent)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_vae_method_report_and_figures(
    processed_dir: Path,
    output_dir: Path,
    figures_dir: Path,
    bbox: BBox,
) -> dict[str, Path]:
    paths = get_vae_output_paths(output_dir)
    vae_figures_dir = figures_dir / "vae_method"
    ensure_directory(vae_figures_dir)
    training_summary = read_json(paths["training_summary_path"])
    cluster_summary = read_json(paths["cluster_summary_path"])
    thresholds = read_json(paths["thresholds_path"])
    synthetic_evaluation = read_json(paths["synthetic_test_evaluation_path"])
    liu_path = processed_dir / "paper_method" / "synthetic_evaluation.json"
    liu_evaluation = read_json(liu_path) if liu_path.exists() else None
    clusters = pd.read_parquet(paths["clusters_path"])
    trajectory_embeddings = pd.read_parquet(paths["trajectory_latent_embeddings_path"])
    clean_scores = pd.read_parquet(paths["clean_test_scores_path"])
    synthetic_scores = pd.read_parquet(paths["synthetic_test_scores_path"])
    manual_review = pd.read_parquet(paths["manual_review_path"]) if paths["manual_review_path"].exists() else pd.DataFrame()

    latent_pca_path = vae_figures_dir / "latent_pca.png"
    route_clusters_path = vae_figures_dir / "route_clusters.png"
    score_hist_path = vae_figures_dir / "score_histogram.png"
    scenario_bars_path = vae_figures_dir / "scenario_recall.png"
    plot_latent_pca(trajectory_embeddings=trajectory_embeddings, clusters=clusters, output_path=latent_pca_path)
    plot_route_clusters(processed_dir=processed_dir, clusters=clusters, bbox=bbox, output_path=route_clusters_path)
    plot_score_histogram(
        clean_scores=clean_scores,
        synthetic_scores=synthetic_scores,
        threshold=float(thresholds["vae_score_threshold"]),
        output_path=score_hist_path,
    )
    plot_scenario_bars(evaluation=synthetic_evaluation, output_path=scenario_bars_path)
    write_vae_report(
        report_path=paths["report_path"],
        training_summary=training_summary,
        cluster_summary=cluster_summary,
        synthetic_evaluation=synthetic_evaluation,
        thresholds=thresholds,
        liu_evaluation=liu_evaluation,
        manual_review=manual_review,
    )
    LOGGER.info("Generated VAE report and figures under %s", vae_figures_dir)
    return {
        "report_path": paths["report_path"],
        "latent_pca_path": latent_pca_path,
        "route_clusters_path": route_clusters_path,
        "score_histogram_path": score_hist_path,
        "scenario_recall_path": scenario_bars_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate beta-VAE method report and figures.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Processed data directory.")
    parser.add_argument("--output-dir", type=Path, help="VAE output directory.")
    parser.add_argument("--figures-dir", type=Path, help="Figures output directory.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    output_dir = args.output_dir or (config.vae_method.output_dir if config else Path("data/processed/vae_method"))
    figures_dir = args.figures_dir or (config.paths.figures_dir if config else Path("reports/figures"))
    bbox = config.bbox if config else BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    generate_vae_method_report_and_figures(
        processed_dir=processed_dir,
        output_dir=output_dir,
        figures_dir=figures_dir,
        bbox=bbox,
    )
    return 0
