from __future__ import annotations

import argparse
from pathlib import Path

from noaa_ais_prep.config import PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import configure_logging
from noaa_ais_prep.vae_clustering import cluster_vae_latent
from noaa_ais_prep.vae_detection import detect_vae_anomalies
from noaa_ais_prep.vae_reporting import generate_vae_method_report_and_figures
from noaa_ais_prep.vae_training import train_beta_vae
from noaa_ais_prep.vae_windows import build_vae_windows


def run_vae_method_pipeline(
    config: PipelineConfig,
    stage: str = "all",
    device: str = "auto",
    overwrite: bool = False,
) -> None:
    processed_dir = config.paths.processed_dir
    output_dir = config.vae_method.output_dir
    vae_config = config.vae_method
    bbox = config.bbox

    if stage in {"all", "windows", "train", "cluster", "detect", "report"}:
        build_vae_windows(
            processed_dir=processed_dir,
            output_dir=output_dir,
            bbox=bbox,
            config=vae_config,
            overwrite=overwrite,
        )
    if stage in {"all", "train", "cluster", "detect", "report"}:
        train_beta_vae(
            processed_dir=processed_dir,
            output_dir=output_dir,
            bbox=bbox,
            config=vae_config,
            device_name=device,
            overwrite=overwrite,
        )
    if stage in {"all", "cluster", "report"}:
        cluster_vae_latent(
            output_dir=output_dir,
            config=vae_config,
            device_name=device,
            overwrite=overwrite,
        )
    if stage in {"all", "detect", "report"}:
        detect_vae_anomalies(
            processed_dir=processed_dir,
            output_dir=output_dir,
            bbox=bbox,
            config=vae_config,
            device_name=device,
            overwrite=overwrite,
        )
    if stage in {"all", "report"}:
        generate_vae_method_report_and_figures(
            processed_dir=processed_dir,
            output_dir=output_dir,
            figures_dir=config.paths.figures_dir,
            bbox=bbox,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the beta-VAE AIS anomaly pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument(
        "--stage",
        choices=["all", "windows", "train", "cluster", "detect", "report"],
        default="all",
        help="Pipeline stage to run.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Training/inference device.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute outputs.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config = load_pipeline_config(args.config)
    run_vae_method_pipeline(config=config, stage=args.stage, device=args.device, overwrite=args.overwrite)
    return 0
