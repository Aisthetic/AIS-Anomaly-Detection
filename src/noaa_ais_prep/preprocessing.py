from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from noaa_ais_prep.config import BBox, PipelineConfig, load_pipeline_config
from noaa_ais_prep.land_mask import LandCrossingChecker, LandMaskConfig
from noaa_ais_prep.splitting import split_by_mmsi
from noaa_ais_prep.trajectory import build_trajectories
from noaa_ais_prep.utils import STANDARD_COLUMNS, configure_logging, ensure_directory, write_json

LOGGER = logging.getLogger(__name__)


def load_filtered_points(interim_dir: Path) -> pd.DataFrame:
    parquet_files = list(interim_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No filtered Parquet files found under {interim_dir}")
    columns = STANDARD_COLUMNS + ["source_date"]
    return pd.read_parquet(interim_dir, columns=columns)


def clean_filtered_points(frame: pd.DataFrame, bbox: BBox, max_sog_knots: float) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["BaseDateTime"] = pd.to_datetime(cleaned["BaseDateTime"], utc=True, errors="coerce")
    cleaned["MMSI"] = pd.to_numeric(cleaned["MMSI"], errors="coerce").astype("Int64")
    numeric_columns = ["LAT", "LON", "SOG", "COG", "Heading", "VesselType", "Status", "Length", "Width", "Draft"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.loc[
        cleaned["MMSI"].notna()
        & (cleaned["MMSI"] > 0)
        & cleaned["BaseDateTime"].notna()
        & cleaned["LAT"].between(-90, 90, inclusive="both")
        & cleaned["LON"].between(-180, 180, inclusive="both")
        & cleaned["LAT"].between(bbox.min_lat, bbox.max_lat, inclusive="both")
        & cleaned["LON"].between(bbox.min_lon, bbox.max_lon, inclusive="both")
        & cleaned["SOG"].between(0, max_sog_knots, inclusive="both")
        & cleaned["COG"].between(0, 360, inclusive="left")
    ].copy()

    cleaned = cleaned.sort_values(["MMSI", "BaseDateTime", "source_date"], kind="stable")
    cleaned = cleaned.drop_duplicates(subset=["MMSI", "BaseDateTime"], keep="first")
    cleaned["MMSI"] = cleaned["MMSI"].astype("int64")
    return cleaned.reset_index(drop=True)


def preprocess_trajectories_dataset(
    interim_dir: Path,
    processed_dir: Path,
    bbox: BBox,
    max_sog_knots: float,
    max_gap_minutes: int,
    min_subtrajectory_points: int,
    train_fraction: float,
    random_seed: int,
    filter_land_crossings: bool = False,
    land_mask_geojson_url: str | None = None,
    land_mask_cache_path: Path | None = None,
) -> dict[str, Path]:
    ensure_directory(processed_dir)
    filtered_points = load_filtered_points(interim_dir)
    cleaned_points = clean_filtered_points(filtered_points, bbox=bbox, max_sog_knots=max_sog_knots)
    land_checker: LandCrossingChecker | None = None
    if filter_land_crossings:
        if not land_mask_geojson_url or land_mask_cache_path is None:
            raise ValueError("Land-crossing filtering requires a GeoJSON source URL and cache path.")
        land_checker = LandCrossingChecker(
            bbox=bbox,
            config=LandMaskConfig(source_url=land_mask_geojson_url, cache_path=land_mask_cache_path),
        )

    trajectories, summary, example_frame = build_trajectories(
        cleaned_points=cleaned_points,
        max_gap_minutes=max_gap_minutes,
        min_points=min_subtrajectory_points,
        land_checker=land_checker,
    )
    if trajectories.empty:
        raise ValueError("No trajectories remained after preprocessing and length filtering.")

    trajectories_path = processed_dir / "trajectories_clean.parquet"
    trajectories.to_parquet(trajectories_path, index=False)

    train_df, test_df, split_df = split_by_mmsi(
        frame=trajectories,
        train_fraction=train_fraction,
        random_seed=random_seed,
    )
    train_path = processed_dir / "train_trajectories.parquet"
    test_path = processed_dir / "test_trajectories.parquet"
    split_path = processed_dir / "split_mmsi.csv"
    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)
    split_df.to_csv(split_path, index=False)

    if not example_frame.empty:
        example_frame.to_parquet(processed_dir / "interpolation_example.parquet", index=False)

    summary_payload = {
        **summary,
        "cleaned_point_rows": int(len(cleaned_points)),
        "final_rows": int(len(trajectories)),
        "unique_mmsi": int(trajectories["MMSI"].nunique()),
        "train_mmsi_count": int(split_df["split"].eq("train").sum()),
        "test_mmsi_count": int(split_df["split"].eq("test").sum()),
        "generated_on": date.today().isoformat(),
    }
    summary_path = processed_dir / "preprocess_summary.json"
    write_json(summary_path, summary_payload)
    LOGGER.info("Saved processed trajectories to %s", trajectories_path)

    return {
        "trajectories_path": trajectories_path,
        "train_path": train_path,
        "test_path": test_path,
        "split_path": split_path,
        "summary_path": summary_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build cleaned AIS trajectories from filtered Parquet data.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--input-dir", type=Path, help="Input directory with filtered bbox Parquet partitions.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for processed trajectory files.")
    parser.add_argument("--start-date", type=str, help="Reserved for config parity.")
    parser.add_argument("--end-date", type=str, help="Reserved for config parity.")
    parser.add_argument("--min-lon", type=float, help="Minimum longitude override.")
    parser.add_argument("--max-lon", type=float, help="Maximum longitude override.")
    parser.add_argument("--min-lat", type=float, help="Minimum latitude override.")
    parser.add_argument("--max-lat", type=float, help="Maximum latitude override.")
    parser.add_argument("--max-sog-knots", type=float, help="Maximum valid SOG in knots.")
    parser.add_argument("--max-gap-minutes", type=int, help="Maximum allowed gap before splitting trajectories.")
    parser.add_argument("--min-subtrajectory-points", type=int, help="Keep only sub-trajectories with more than this many points.")
    parser.add_argument("--train-fraction", type=float, help="Fraction of MMSIs assigned to training.")
    parser.add_argument("--random-seed", type=int, help="Deterministic random seed for train/test split.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(
    args: argparse.Namespace,
) -> tuple[Path, Path, BBox, float, int, int, float, int, bool, str | None, Path | None]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    if config is None and any(
        value is None for value in [args.min_lon, args.max_lon, args.min_lat, args.max_lat]
    ):
        LOGGER.info("Using built-in default bounding box because no config file was provided.")

    input_dir = args.input_dir or (config.paths.interim_dir if config else Path("data/interim/ais_bbox"))
    output_dir = args.output_dir or (config.paths.processed_dir if config else Path("data/processed"))
    if config:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else config.bbox.min_lon,
            max_lon=args.max_lon if args.max_lon is not None else config.bbox.max_lon,
            min_lat=args.min_lat if args.min_lat is not None else config.bbox.min_lat,
            max_lat=args.max_lat if args.max_lat is not None else config.bbox.max_lat,
        )
        max_sog_knots = args.max_sog_knots if args.max_sog_knots is not None else config.processing.max_sog_knots
        max_gap_minutes = args.max_gap_minutes if args.max_gap_minutes is not None else config.processing.max_gap_minutes
        min_subtrajectory_points = (
            args.min_subtrajectory_points
            if args.min_subtrajectory_points is not None
            else config.processing.min_subtrajectory_points
        )
        train_fraction = args.train_fraction if args.train_fraction is not None else config.processing.train_fraction
        random_seed = args.random_seed if args.random_seed is not None else config.processing.random_seed
        filter_land_crossings = config.processing.filter_land_crossings
        land_mask_geojson_url = config.processing.land_mask_geojson_url
        land_mask_cache_path = Path(config.processing.land_mask_cache_path)
    else:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else -74.18,
            max_lon=args.max_lon if args.max_lon is not None else -73.88,
            min_lat=args.min_lat if args.min_lat is not None else 40.48,
            max_lat=args.max_lat if args.max_lat is not None else 40.72,
        )
        max_sog_knots = args.max_sog_knots if args.max_sog_knots is not None else 60.0
        max_gap_minutes = args.max_gap_minutes if args.max_gap_minutes is not None else 10
        min_subtrajectory_points = args.min_subtrajectory_points if args.min_subtrajectory_points is not None else 100
        train_fraction = args.train_fraction if args.train_fraction is not None else 0.8
        random_seed = args.random_seed if args.random_seed is not None else 42
        filter_land_crossings = False
        land_mask_geojson_url = None
        land_mask_cache_path = None

    return (
        input_dir,
        output_dir,
        bbox,
        max_sog_knots,
        max_gap_minutes,
        min_subtrajectory_points,
        train_fraction,
        random_seed,
        filter_land_crossings,
        land_mask_geojson_url,
        land_mask_cache_path,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    (
        input_dir,
        output_dir,
        bbox,
        max_sog_knots,
        max_gap_minutes,
        min_subtrajectory_points,
        train_fraction,
        random_seed,
        filter_land_crossings,
        land_mask_geojson_url,
        land_mask_cache_path,
    ) = _resolve_runtime_config(args)
    preprocess_trajectories_dataset(
        interim_dir=input_dir,
        processed_dir=output_dir,
        bbox=bbox,
        max_sog_knots=max_sog_knots,
        max_gap_minutes=max_gap_minutes,
        min_subtrajectory_points=min_subtrajectory_points,
        train_fraction=train_fraction,
        random_seed=random_seed,
        filter_land_crossings=filter_land_crossings,
        land_mask_geojson_url=land_mask_geojson_url,
        land_mask_cache_path=land_mask_cache_path,
    )
    return 0
