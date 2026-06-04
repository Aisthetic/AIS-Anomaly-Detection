from __future__ import annotations

import argparse
import logging
from pathlib import Path

from noaa_ais_prep.config import load_pipeline_config
from noaa_ais_prep.download import download_date_range
from noaa_ais_prep.filtering import filter_date_range
from noaa_ais_prep.plotting import generate_validation_figures
from noaa_ais_prep.preprocessing import preprocess_trajectories_dataset
from noaa_ais_prep.reporting import generate_quality_report
from noaa_ais_prep.sequences import build_sequence_datasets
from noaa_ais_prep.utils import configure_logging

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the complete NOAA AIS dataset preparation pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--make-plots", action="store_true", help="Generate validation figures at the end.")
    parser.add_argument("--overwrite-filter", action="store_true", help="Rebuild filtered bbox partitions.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config = load_pipeline_config(args.config)

    raw_manifest_path = config.paths.raw_dir / "download_manifest.csv"
    filtered_manifest_path = config.paths.interim_dir.parent / f"{config.paths.interim_dir.name}_manifest.csv"

    download_date_range(
        start_date=config.start_date,
        end_date=config.end_date,
        output_dir=config.paths.raw_dir,
        manifest_path=raw_manifest_path,
        url_pattern=config.download_url_pattern,
    )
    filter_date_range(
        input_dir=config.paths.raw_dir,
        output_dir=config.paths.interim_dir,
        start_date=config.start_date,
        end_date=config.end_date,
        bbox=config.bbox,
        chunk_size=config.processing.chunk_size,
        max_sog_knots=config.processing.max_sog_knots,
        manifest_path=filtered_manifest_path,
        overwrite=args.overwrite_filter,
    )
    preprocess_trajectories_dataset(
        interim_dir=config.paths.interim_dir,
        processed_dir=config.paths.processed_dir,
        bbox=config.bbox,
        max_sog_knots=config.processing.max_sog_knots,
        max_gap_minutes=config.processing.max_gap_minutes,
        min_subtrajectory_points=config.processing.min_subtrajectory_points,
        train_fraction=config.processing.train_fraction,
        random_seed=config.processing.random_seed,
        filter_land_crossings=config.processing.filter_land_crossings,
        land_mask_geojson_url=config.processing.land_mask_geojson_url,
        land_mask_cache_path=Path(config.processing.land_mask_cache_path),
    )
    build_sequence_datasets(
        processed_dir=config.paths.processed_dir,
        sequence_length=config.processing.sequence_length,
    )
    generate_quality_report(
        raw_manifest_path=raw_manifest_path,
        filtered_manifest_path=filtered_manifest_path,
        interim_dir=config.paths.interim_dir,
        processed_dir=config.paths.processed_dir,
    )
    if args.make_plots:
        generate_validation_figures(
            processed_dir=config.paths.processed_dir,
            figures_dir=config.paths.figures_dir,
            bbox=config.bbox,
        )
    LOGGER.info("Pipeline completed successfully.")
    return 0
