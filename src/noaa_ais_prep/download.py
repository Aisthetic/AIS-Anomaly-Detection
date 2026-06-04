from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from noaa_ais_prep.config import PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import configure_logging, daterange, ensure_directory

LOGGER = logging.getLogger(__name__)


def build_download_url(day: date, pattern: str) -> str:
    return pattern.format(year=day.year, month=day.month, day=day.day)


def download_file(session: requests.Session, url: str, destination: Path) -> int:
    temp_path = destination.with_suffix(destination.suffix + ".part")
    with session.get(url, stream=True, timeout=(10, 180)) as response:
        response.raise_for_status()
        with temp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    temp_path.replace(destination)
    return destination.stat().st_size


def download_date_range(
    start_date: date,
    end_date: date,
    output_dir: Path,
    manifest_path: Path,
    url_pattern: str,
) -> pd.DataFrame:
    ensure_directory(output_dir)
    session = requests.Session()
    records: list[dict[str, object]] = []

    for day in tqdm(list(daterange(start_date, end_date)), desc="Downloading NOAA AIS"):
        url = build_download_url(day, url_pattern)
        local_path = output_dir / Path(url).name
        error_message = ""
        file_size = local_path.stat().st_size if local_path.exists() else 0

        if local_path.exists() and file_size > 0:
            status = "skipped_exists"
            LOGGER.info("Skipping existing download for %s", local_path.name)
        else:
            try:
                file_size = download_file(session, url, local_path)
                status = "downloaded"
                LOGGER.info("Downloaded %s (%s bytes)", local_path.name, file_size)
            except requests.HTTPError as exc:
                status = "http_error"
                error_message = str(exc)
                LOGGER.error("HTTP error downloading %s: %s", url, exc)
                if local_path.with_suffix(local_path.suffix + ".part").exists():
                    local_path.with_suffix(local_path.suffix + ".part").unlink()
                file_size = 0
            except requests.RequestException as exc:
                status = "request_error"
                error_message = str(exc)
                LOGGER.error("Request error downloading %s: %s", url, exc)
                if local_path.with_suffix(local_path.suffix + ".part").exists():
                    local_path.with_suffix(local_path.suffix + ".part").unlink()
                file_size = 0

        records.append(
            {
                "date": day.isoformat(),
                "url": url,
                "local_path": str(local_path),
                "file_size_bytes": int(file_size),
                "download_status": status,
                "error_message": error_message,
            }
        )

    manifest = pd.DataFrame(records)
    manifest.to_csv(manifest_path, index=False)
    LOGGER.info("Wrote download manifest to %s", manifest_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download NOAA MarineCadastre AIS ZIP files.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--start-date", type=str, help="Start date in YYYY-MM-DD format.")
    parser.add_argument("--end-date", type=str, help="End date in YYYY-MM-DD format.")
    parser.add_argument("--year", type=int, help="Expected year for the download range.")
    parser.add_argument("--output-dir", type=Path, help="Directory for downloaded ZIP files.")
    parser.add_argument("--manifest-path", type=Path, help="Path for the download manifest CSV.")
    parser.add_argument(
        "--url-pattern",
        type=str,
        help="Download URL pattern. Example: https://.../{year}/AIS_{year}_{month:02d}_{day:02d}.zip",
    )
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[date, date, int, Path, Path, str]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    if config is None and (not args.start_date or not args.end_date):
        raise ValueError("Provide --config or both --start-date and --end-date.")

    start_date = date.fromisoformat(args.start_date) if args.start_date else config.start_date  # type: ignore[union-attr]
    end_date = date.fromisoformat(args.end_date) if args.end_date else config.end_date  # type: ignore[union-attr]
    year = args.year if args.year is not None else (config.year if config else start_date.year)
    output_dir = args.output_dir or (config.paths.raw_dir if config else Path("data/raw/noaa_ais"))
    manifest_path = args.manifest_path or output_dir / "download_manifest.csv"
    url_pattern = args.url_pattern or (
        config.download_url_pattern
        if config
        else "https://coast.noaa.gov/htdata/CMSP/AISDataHandler/{year}/AIS_{year}_{month:02d}_{day:02d}.zip"
    )

    if start_date.year != year or end_date.year != year:
        raise ValueError("start_date, end_date, and year must align for the NOAA yearly directory.")

    return start_date, end_date, year, output_dir, manifest_path, url_pattern


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    try:
        start_date, end_date, _, output_dir, manifest_path, url_pattern = _resolve_runtime_config(args)
    except ValueError as exc:
        parser.error(str(exc))
    download_date_range(
        start_date=start_date,
        end_date=end_date,
        output_dir=output_dir,
        manifest_path=manifest_path,
        url_pattern=url_pattern,
    )
    return 0
