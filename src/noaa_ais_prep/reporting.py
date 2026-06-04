from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from noaa_ais_prep.config import PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import configure_logging, read_json

LOGGER = logging.getLogger(__name__)


def count_parquet_rows(path: Path) -> int:
    parquet_files = list(path.rglob("*.parquet")) if path.is_dir() else [path]
    if not parquet_files:
        return 0
    return sum(pq.ParquetFile(parquet_file).metadata.num_rows for parquet_file in parquet_files)


def _format_summary_table(series: pd.Series) -> list[str]:
    return [f"| {index} | {value:.4f} |" for index, value in series.items()]


def generate_quality_report(
    raw_manifest_path: Path,
    filtered_manifest_path: Path,
    interim_dir: Path,
    processed_dir: Path,
) -> Path:
    trajectories_path = processed_dir / "trajectories_clean.parquet"
    split_path = processed_dir / "split_mmsi.csv"
    summary_path = processed_dir / "preprocess_summary.json"
    train_npz_path = processed_dir / "transformer_train.npz"
    test_npz_path = processed_dir / "transformer_test.npz"
    report_path = processed_dir / "quality_report.md"

    if not trajectories_path.exists():
        raise FileNotFoundError(f"Processed trajectories not found: {trajectories_path}")

    trajectories = pd.read_parquet(trajectories_path)
    split_df = pd.read_csv(split_path) if split_path.exists() else pd.DataFrame(columns=["MMSI", "split"])
    summary = read_json(summary_path) if summary_path.exists() else {}
    raw_manifest = pd.read_csv(raw_manifest_path) if raw_manifest_path.exists() else pd.DataFrame()
    filtered_manifest = pd.read_csv(filtered_manifest_path) if filtered_manifest_path.exists() else pd.DataFrame()
    train_npz = np.load(train_npz_path)
    test_npz = np.load(test_npz_path)

    filtered_rows_count = count_parquet_rows(interim_dir)
    downloaded_files_count = int(
        raw_manifest["download_status"].isin(["downloaded", "skipped_exists"]).sum()
    ) if not raw_manifest.empty else 0
    trajectory_lengths = trajectories.groupby("trajectory_id").size()
    missing_percentages = (trajectories.isna().mean() * 100).sort_index()
    sog_summary = trajectories["SOG"].describe(percentiles=[0.25, 0.5, 0.75])
    cog_summary = trajectories["COG"].describe(percentiles=[0.25, 0.5, 0.75])
    train_mmsi_count = int(split_df["split"].eq("train").sum()) if not split_df.empty else 0
    test_mmsi_count = int(split_df["split"].eq("test").sum()) if not split_df.empty else 0
    train_sequence_count = int(train_npz["X"].shape[0])
    test_sequence_count = int(test_npz["X"].shape[0])
    filtered_days = int(filtered_manifest["status"].eq("success").sum()) if not filtered_manifest.empty else 0

    lines: list[str] = [
        "# Quality Report",
        "",
        "## Dataset Overview",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Raw downloaded files count | {downloaded_files_count} |",
        f"| Filtered rows count | {filtered_rows_count} |",
        f"| Filtered days with data | {filtered_days} |",
        f"| Number of unique MMSI | {int(trajectories['MMSI'].nunique())} |",
        f"| Number of final trajectories | {int(summary.get('candidate_trajectories', trajectory_lengths.size))} |",
        f"| Number of trajectories kept after >100-point filtering | {int(summary.get('kept_trajectories', trajectory_lengths.size))} |",
        f"| Average trajectory length | {trajectory_lengths.mean():.2f} |",
        f"| Median trajectory length | {trajectory_lengths.median():.2f} |",
        f"| Min trajectory length | {trajectory_lengths.min():.0f} |",
        f"| Max trajectory length | {trajectory_lengths.max():.0f} |",
        f"| Number of interpolated points | {int(trajectories['is_interpolated'].sum())} |",
        f"| Train MMSI count | {train_mmsi_count} |",
        f"| Test MMSI count | {test_mmsi_count} |",
        f"| Train sequence count | {train_sequence_count} |",
        f"| Test sequence count | {test_sequence_count} |",
        "",
        "## Missing Values by Column",
        "",
        "| Column | Missing % |",
        "| --- | ---: |",
    ]
    lines.extend([f"| {column} | {value:.2f} |" for column, value in missing_percentages.items()])
    lines.extend(
        [
            "",
            "## SOG Distribution Summary",
            "",
            "| Statistic | Value |",
            "| --- | ---: |",
        ]
    )
    lines.extend(_format_summary_table(sog_summary))
    lines.extend(
        [
            "",
            "## COG Distribution Summary",
            "",
            "| Statistic | Value |",
            "| --- | ---: |",
        ]
    )
    lines.extend(_format_summary_table(cog_summary))

    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote quality report to %s", report_path)
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a markdown quality report for prepared AIS trajectories.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--raw-manifest-path", type=Path, help="Path to raw download manifest.")
    parser.add_argument("--filtered-manifest-path", type=Path, help="Path to bbox filter manifest.")
    parser.add_argument("--interim-dir", type=Path, help="Filtered bbox Parquet directory.")
    parser.add_argument("--processed-dir", type=Path, help="Processed data directory.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    interim_dir = args.interim_dir or (config.paths.interim_dir if config else Path("data/interim/ais_bbox"))
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    raw_manifest_path = args.raw_manifest_path or (
        (config.paths.raw_dir if config else Path("data/raw/noaa_ais")) / "download_manifest.csv"
    )
    filtered_manifest_path = args.filtered_manifest_path or interim_dir.parent / f"{interim_dir.name}_manifest.csv"
    generate_quality_report(
        raw_manifest_path=raw_manifest_path,
        filtered_manifest_path=filtered_manifest_path,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
    )
    return 0
