from __future__ import annotations

import argparse
import logging
import re
import shutil
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from noaa_ais_prep.config import BBox, PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import STANDARD_COLUMNS, configure_logging, daterange, ensure_directory

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG"]
NUMERIC_COLUMNS = ["LAT", "LON", "SOG", "COG", "Heading", "IMO", "VesselType", "Status", "Length", "Width", "Draft", "Cargo"]
STRING_COLUMNS = ["VesselName", "CallSign", "TransceiverClass"]

COLUMN_ALIASES = {
    "mmsi": "MMSI",
    "basedatetime": "BaseDateTime",
    "datetime": "BaseDateTime",
    "timestamp": "BaseDateTime",
    "base_date_time": "BaseDateTime",
    "lat": "LAT",
    "latitude": "LAT",
    "lon": "LON",
    "longitude": "LON",
    "long": "LON",
    "sog": "SOG",
    "speedoverground": "SOG",
    "cog": "COG",
    "courseoverground": "COG",
    "heading": "Heading",
    "vesselname": "VesselName",
    "shipname": "VesselName",
    "imo": "IMO",
    "imonumber": "IMO",
    "callsign": "CallSign",
    "call_sign": "CallSign",
    "vesseltype": "VesselType",
    "shiptype": "VesselType",
    "status": "Status",
    "navigationalstatus": "Status",
    "length": "Length",
    "lengthm": "Length",
    "width": "Width",
    "beam": "Width",
    "widthm": "Width",
    "draft": "Draft",
    "draught": "Draft",
    "cargo": "Cargo",
    "transceiverclass": "TransceiverClass",
    "class": "TransceiverClass",
}


def normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def resolve_column_mapping(columns: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for column in columns:
        normalized = normalize_column_name(column)
        standard_name = COLUMN_ALIASES.get(normalized)
        if standard_name and standard_name not in mapping:
            mapping[standard_name] = column
    missing = [column for column in REQUIRED_COLUMNS if column not in mapping]
    if missing:
        raise ValueError(f"Missing required NOAA AIS columns: {missing}")
    return mapping


def get_csv_member_name(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not members:
            raise FileNotFoundError(f"No CSV file found inside {zip_path}")
        return members[0]


def clean_filtered_chunk(
    chunk: pd.DataFrame,
    mapping: dict[str, str],
    bbox: BBox,
    source_date: date,
    max_sog_knots: float,
) -> pd.DataFrame:
    renamed = chunk.rename(columns={raw: standard for standard, raw in mapping.items()})

    for column in STANDARD_COLUMNS:
        if column not in renamed.columns:
            renamed[column] = pd.NA

    for column in STRING_COLUMNS:
        renamed[column] = renamed[column].astype("string").str.strip()
        renamed[column] = renamed[column].replace("", pd.NA)

    renamed["BaseDateTime"] = pd.to_datetime(renamed["BaseDateTime"], utc=True, errors="coerce")
    renamed["MMSI"] = pd.to_numeric(renamed["MMSI"], errors="coerce").astype("Int64")
    for column in NUMERIC_COLUMNS:
        renamed[column] = pd.to_numeric(renamed[column], errors="coerce")

    filtered = renamed.loc[
        renamed["MMSI"].notna()
        & (renamed["MMSI"] > 0)
        & renamed["BaseDateTime"].notna()
        & renamed["LAT"].between(-90, 90, inclusive="both")
        & renamed["LON"].between(-180, 180, inclusive="both")
        & renamed["LAT"].between(bbox.min_lat, bbox.max_lat, inclusive="both")
        & renamed["LON"].between(bbox.min_lon, bbox.max_lon, inclusive="both")
        & renamed["SOG"].between(0, max_sog_knots, inclusive="both")
        & renamed["COG"].between(0, 360, inclusive="left")
    ].copy()

    if filtered.empty:
        return filtered

    filtered["MMSI"] = filtered["MMSI"].astype("int64")
    filtered["source_date"] = source_date.isoformat()
    filtered = filtered.drop_duplicates().sort_values(["MMSI", "BaseDateTime"], kind="stable")
    return filtered[STANDARD_COLUMNS + ["source_date"]]


def filter_zip_to_parquet(
    zip_path: Path,
    output_dir: Path,
    bbox: BBox,
    source_date: date,
    chunk_size: int,
    max_sog_knots: float,
    overwrite: bool = False,
) -> dict[str, object]:
    partition_dir = output_dir / f"date={source_date.isoformat()}"
    if overwrite and partition_dir.exists():
        shutil.rmtree(partition_dir)
    if partition_dir.exists() and list(partition_dir.glob("*.parquet")):
        return {
            "date": source_date.isoformat(),
            "source_zip": str(zip_path),
            "rows_read": 0,
            "rows_kept": 0,
            "part_files": 0,
            "status": "skipped_exists",
            "error_message": "",
        }

    csv_member = get_csv_member_name(zip_path)
    header_columns: list[str]
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(csv_member) as handle:
            header_columns = pd.read_csv(handle, nrows=0).columns.tolist()
    mapping = resolve_column_mapping(header_columns)
    usecols = list(mapping.values())

    rows_read = 0
    rows_kept = 0
    part_files = 0
    ensure_directory(partition_dir)

    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(csv_member) as handle:
            reader = pd.read_csv(
                handle,
                usecols=usecols,
                dtype=str,
                chunksize=chunk_size,
                low_memory=False,
                on_bad_lines="skip",
            )
            for chunk in reader:
                rows_read += len(chunk)
                cleaned = clean_filtered_chunk(
                    chunk=chunk,
                    mapping=mapping,
                    bbox=bbox,
                    source_date=source_date,
                    max_sog_knots=max_sog_knots,
                )
                if cleaned.empty:
                    continue
                part_path = partition_dir / f"part-{part_files:05d}.parquet"
                cleaned.to_parquet(part_path, index=False)
                rows_kept += len(cleaned)
                part_files += 1

    if rows_kept == 0 and partition_dir.exists():
        shutil.rmtree(partition_dir)

    return {
        "date": source_date.isoformat(),
        "source_zip": str(zip_path),
        "rows_read": rows_read,
        "rows_kept": rows_kept,
        "part_files": part_files,
        "status": "success" if rows_kept > 0 else "empty_filtered_day",
        "error_message": "",
    }


def filter_date_range(
    input_dir: Path,
    output_dir: Path,
    start_date: date,
    end_date: date,
    bbox: BBox,
    chunk_size: int,
    max_sog_knots: float,
    manifest_path: Path,
    overwrite: bool = False,
) -> pd.DataFrame:
    ensure_directory(output_dir)
    records: list[dict[str, object]] = []

    for day in tqdm(list(daterange(start_date, end_date)), desc="Filtering bbox"):
        zip_path = input_dir / f"AIS_{day.year}_{day.month:02d}_{day.day:02d}.zip"
        if not zip_path.exists():
            records.append(
                {
                    "date": day.isoformat(),
                    "source_zip": str(zip_path),
                    "rows_read": 0,
                    "rows_kept": 0,
                    "part_files": 0,
                    "status": "missing_zip",
                    "error_message": "ZIP file not found",
                }
            )
            LOGGER.warning("Missing NOAA AIS ZIP for %s", day.isoformat())
            continue

        try:
            record = filter_zip_to_parquet(
                zip_path=zip_path,
                output_dir=output_dir,
                bbox=bbox,
                source_date=day,
                chunk_size=chunk_size,
                max_sog_knots=max_sog_knots,
                overwrite=overwrite,
            )
        except zipfile.BadZipFile as exc:
            record = {
                "date": day.isoformat(),
                "source_zip": str(zip_path),
                "rows_read": 0,
                "rows_kept": 0,
                "part_files": 0,
                "status": "bad_zip",
                "error_message": str(exc),
            }
            LOGGER.error("Bad ZIP file for %s: %s", zip_path, exc)
        except (ValueError, pd.errors.EmptyDataError, FileNotFoundError) as exc:
            record = {
                "date": day.isoformat(),
                "source_zip": str(zip_path),
                "rows_read": 0,
                "rows_kept": 0,
                "part_files": 0,
                "status": "unexpected_columns",
                "error_message": str(exc),
            }
            LOGGER.error("Failed to filter %s: %s", zip_path, exc)

        records.append(record)

    manifest = pd.DataFrame(records)
    ensure_directory(manifest_path.parent)
    manifest.to_csv(manifest_path, index=False)
    LOGGER.info("Wrote bbox filter manifest to %s", manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Filter NOAA AIS ZIP files to a bounding box.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--input-dir", type=Path, help="Directory containing NOAA AIS ZIP files.")
    parser.add_argument("--output-dir", type=Path, help="Directory for partitioned filtered Parquet files.")
    parser.add_argument("--manifest-path", type=Path, help="Path to bbox filter manifest CSV.")
    parser.add_argument("--start-date", type=str, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", type=str, help="End date in YYYY-MM-DD format.")
    parser.add_argument("--min-lon", type=float, help="Minimum longitude.")
    parser.add_argument("--max-lon", type=float, help="Maximum longitude.")
    parser.add_argument("--min-lat", type=float, help="Minimum latitude.")
    parser.add_argument("--max-lat", type=float, help="Maximum latitude.")
    parser.add_argument("--chunk-size", type=int, help="CSV chunk size.")
    parser.add_argument("--max-sog-knots", type=float, help="Maximum valid SOG in knots.")
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing filtered partitions.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, date, date, BBox, int, float, bool]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    if config is None and (not args.start_date or not args.end_date):
        raise ValueError("Provide --config or both --start-date and --end-date.")

    input_dir = args.input_dir or (config.paths.raw_dir if config else Path("data/raw/noaa_ais"))
    output_dir = args.output_dir or (config.paths.interim_dir if config else Path("data/interim/ais_bbox"))
    manifest_path = args.manifest_path or output_dir.parent / f"{output_dir.name}_manifest.csv"
    start_date = date.fromisoformat(args.start_date) if args.start_date else config.start_date  # type: ignore[union-attr]
    end_date = date.fromisoformat(args.end_date) if args.end_date else config.end_date  # type: ignore[union-attr]

    if config:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else config.bbox.min_lon,
            max_lon=args.max_lon if args.max_lon is not None else config.bbox.max_lon,
            min_lat=args.min_lat if args.min_lat is not None else config.bbox.min_lat,
            max_lat=args.max_lat if args.max_lat is not None else config.bbox.max_lat,
        )
        chunk_size = args.chunk_size or config.processing.chunk_size
        max_sog_knots = args.max_sog_knots if args.max_sog_knots is not None else config.processing.max_sog_knots
    else:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else -74.18,
            max_lon=args.max_lon if args.max_lon is not None else -73.88,
            min_lat=args.min_lat if args.min_lat is not None else 40.48,
            max_lat=args.max_lat if args.max_lat is not None else 40.72,
        )
        chunk_size = args.chunk_size or 100_000
        max_sog_knots = args.max_sog_knots if args.max_sog_knots is not None else 60.0

    return input_dir, output_dir, manifest_path, start_date, end_date, bbox, chunk_size, max_sog_knots, args.overwrite


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    try:
        input_dir, output_dir, manifest_path, start_date, end_date, bbox, chunk_size, max_sog_knots, overwrite = _resolve_runtime_config(args)
    except ValueError as exc:
        parser.error(str(exc))
    filter_date_range(
        input_dir=input_dir,
        output_dir=output_dir,
        start_date=start_date,
        end_date=end_date,
        bbox=bbox,
        chunk_size=chunk_size,
        max_sog_knots=max_sog_knots,
        manifest_path=manifest_path,
        overwrite=overwrite,
    )
    return 0
