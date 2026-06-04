from __future__ import annotations

import argparse
import logging
from pathlib import Path

from noaa_ais_prep.config import BBox, PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_clustering import cluster_and_save_trajectories
from noaa_ais_prep.paper_detection import build_real_anomaly_scores, evaluate_synthetic_anomalies
from noaa_ais_prep.paper_dtw import compute_and_save_dtw_distances
from noaa_ais_prep.paper_method import prepare_paper_method_stage1
from noaa_ais_prep.paper_reporting import generate_paper_method_report_and_figures
from noaa_ais_prep.paper_sequences import extract_normal_trajectory_corpus
from noaa_ais_prep.paper_training import train_model
from noaa_ais_prep.utils import configure_logging

LOGGER = logging.getLogger(__name__)


def run_paper_method_pipeline(
    config: PipelineConfig,
    stage: str = "all",
    device: str = "auto",
    overwrite: bool = False,
) -> None:
    processed_dir = config.paths.processed_dir
    output_dir = config.paper_method.output_dir
    bbox = config.bbox
    paper_config = config.paper_method
    sequence_length = config.processing.sequence_length
    train_fraction = config.processing.train_fraction

    if stage in {"all", "dtw", "cluster", "sequences", "train", "detect", "report"}:
        prepare_paper_method_stage1(
            trajectories_path=processed_dir / "trajectories_clean.parquet",
            output_dir=output_dir,
            bbox=bbox,
            config=paper_config,
            overwrite=overwrite,
        )
    if stage in {"all", "dtw", "cluster", "sequences", "train", "detect", "report"}:
        compute_and_save_dtw_distances(output_dir=output_dir, bbox=bbox, config=paper_config, overwrite=overwrite)
    if stage in {"all", "cluster", "sequences", "train", "detect", "report"}:
        cluster_and_save_trajectories(output_dir=output_dir, config=paper_config, overwrite=overwrite)
    if stage in {"all", "sequences", "train", "detect", "report"}:
        extract_normal_trajectory_corpus(
            processed_dir=processed_dir,
            output_dir=output_dir,
            train_fraction=train_fraction,
            sequence_length=sequence_length,
            validation_fraction=paper_config.transformer_validation_fraction,
            random_seed=paper_config.normal_only_split_seed,
            overwrite=overwrite,
        )
    if stage in {"all", "train", "detect", "report"}:
        train_model(output_dir=output_dir, config=paper_config, device_name=device, overwrite=overwrite)
    if stage in {"all", "detect", "report"}:
        build_real_anomaly_scores(output_dir=output_dir, bbox=bbox, config=paper_config, device_name=device, overwrite=overwrite)
        evaluate_synthetic_anomalies(output_dir=output_dir, bbox=bbox, config=paper_config, device_name=device, overwrite=overwrite)
    if stage in {"all", "report"}:
        generate_paper_method_report_and_figures(
            processed_dir=processed_dir,
            paper_output_dir=output_dir,
            figures_dir=config.paths.figures_dir,
            bbox=bbox,
        )
    LOGGER.info("Paper-method pipeline stage '%s' completed.", stage)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Liu-style paper pipeline on the prepared NOAA AIS dataset.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument(
        "--stage",
        choices=["all", "dtw", "cluster", "sequences", "train", "detect", "report"],
        default="all",
        help="Pipeline stage to run, with prerequisites auto-executed as needed.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Training/inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute stage outputs even if they already exist.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config = load_pipeline_config(args.config)
    run_paper_method_pipeline(config=config, stage=args.stage, device=args.device, overwrite=args.overwrite)
    return 0
