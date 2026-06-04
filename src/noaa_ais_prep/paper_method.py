from __future__ import annotations

import argparse
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import BBox, PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import classify_vessel_type_group, configure_logging, ensure_directory, write_json

LOGGER = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_000.0
EPS = 1e-9


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe_value(item) for item in value]
    return value


def project_lon_lat_to_local_xy(
    lon: np.ndarray,
    lat: np.ndarray,
    reference_lon: float,
    reference_lat: float,
) -> tuple[np.ndarray, np.ndarray]:
    lon_rad = np.deg2rad(lon)
    lat_rad = np.deg2rad(lat)
    ref_lon_rad = math.radians(reference_lon)
    ref_lat_rad = math.radians(reference_lat)
    x = EARTH_RADIUS_M * (lon_rad - ref_lon_rad) * math.cos(ref_lat_rad)
    y = EARTH_RADIUS_M * (lat_rad - ref_lat_rad)
    return x, y


def circular_mean_degrees(values: np.ndarray) -> float:
    if values.size == 0:
        return float("nan")
    radians = np.deg2rad(values)
    angle = math.degrees(math.atan2(np.sin(radians).mean(), np.cos(radians).mean()))
    return (angle + 360.0) % 360.0


def circular_abs_diff_degrees(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def point_to_segment_distance(point: np.ndarray, segment_start: np.ndarray, segment_end: np.ndarray) -> float:
    segment = segment_end - segment_start
    length_sq = float(np.dot(segment, segment))
    if length_sq <= EPS:
        return float(np.linalg.norm(point - segment_start))
    projection = float(np.dot(point - segment_start, segment) / length_sq)
    projection = max(0.0, min(1.0, projection))
    nearest = segment_start + projection * segment
    return float(np.linalg.norm(point - nearest))


def point_to_segment_distances(points: np.ndarray, segment_start: np.ndarray, segment_end: np.ndarray) -> np.ndarray:
    segment = segment_end - segment_start
    length_sq = float(np.dot(segment, segment))
    if length_sq <= EPS:
        return np.linalg.norm(points - segment_start, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        projection = ((points - segment_start) @ segment) / length_sq
    projection = np.clip(projection, 0.0, 1.0)
    nearest = segment_start + projection[:, None] * segment
    return np.linalg.norm(points - nearest, axis=1)


def angle_distance_m(reference_segment: np.ndarray, raw_segment: np.ndarray) -> float:
    reference_length = float(np.linalg.norm(reference_segment))
    raw_length = float(np.linalg.norm(raw_segment))
    if reference_length <= EPS or raw_length <= EPS:
        return 0.0
    cosine = float(np.dot(reference_segment, raw_segment) / (reference_length * raw_length))
    cosine = max(-1.0, min(1.0, cosine))
    theta = math.acos(cosine)
    return raw_length if theta >= (math.pi / 2.0) else raw_length * math.sin(theta)


def perpendicular_distance_m(
    raw_start: np.ndarray,
    raw_end: np.ndarray,
    representative_start: np.ndarray,
    representative_end: np.ndarray,
) -> float:
    d1 = point_to_segment_distance(raw_start, representative_start, representative_end)
    d2 = point_to_segment_distance(raw_end, representative_start, representative_end)
    if d1 <= EPS and d2 <= EPS:
        return 0.0
    return (d1 * d1 + d2 * d2) / max(d1 + d2, EPS)


def mdl_no_partition_cost(points_xy: np.ndarray) -> float:
    if len(points_xy) < 2:
        return 0.0
    diffs = points_xy[1:] - points_xy[:-1]
    segment_lengths = np.linalg.norm(diffs, axis=1)
    return float(np.log2(np.maximum(segment_lengths, EPS)).sum())


def mdl_partition_cost(points_xy: np.ndarray) -> float:
    if len(points_xy) < 2:
        return 0.0
    representative_start = points_xy[0]
    representative_end = points_xy[-1]
    representative_segment = representative_end - representative_start
    representative_length = float(np.linalg.norm(representative_segment))
    model_length = math.log2(max(representative_length, EPS))

    raw_start = points_xy[:-1]
    raw_end = points_xy[1:]
    raw_segments = raw_end - raw_start
    raw_lengths = np.linalg.norm(raw_segments, axis=1)

    d1 = point_to_segment_distances(raw_start, representative_start, representative_end)
    d2 = point_to_segment_distances(raw_end, representative_start, representative_end)
    perpendicular = np.where(
        (d1 <= EPS) & (d2 <= EPS),
        0.0,
        (d1 * d1 + d2 * d2) / np.maximum(d1 + d2, EPS),
    )

    if representative_length <= EPS:
        angular = np.zeros_like(raw_lengths)
    else:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            cosine = (raw_segments @ representative_segment) / np.maximum(raw_lengths * representative_length, EPS)
        cosine = np.clip(cosine, -1.0, 1.0)
        theta = np.arccos(cosine)
        angular = np.where(theta >= (math.pi / 2.0), raw_lengths, raw_lengths * np.sin(theta))
        angular = np.where(raw_lengths <= EPS, 0.0, angular)

    data_cost = np.log2(np.maximum(perpendicular, EPS)).sum() + np.log2(np.maximum(angular, EPS)).sum()
    return float(model_length + data_cost)


def select_mdl_feature_indices(points_xy: np.ndarray, cost_advantage: float = 0.0) -> list[int]:
    num_points = len(points_xy)
    if num_points <= 2:
        return list(range(num_points))

    feature_indices = [0]
    anchor = 0
    cursor = 2

    while cursor < num_points:
        candidate_slice = points_xy[anchor : cursor + 1]
        mdl_par = mdl_partition_cost(candidate_slice)
        mdl_nopar = mdl_no_partition_cost(candidate_slice)

        if mdl_par > mdl_nopar + cost_advantage:
            split_index = cursor - 1
            if split_index > anchor:
                feature_indices.append(split_index)
                anchor = split_index
                cursor = anchor + 2
                continue
        cursor += 1

    if feature_indices[-1] != num_points - 1:
        feature_indices.append(num_points - 1)
    return feature_indices


def compress_trajectory_group(group: pd.DataFrame, cost_advantage: float) -> pd.DataFrame:
    ordered = group.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
    points_xy = ordered[["x_m", "y_m"]].to_numpy(dtype=float)
    feature_indices = select_mdl_feature_indices(points_xy, cost_advantage=cost_advantage)
    compressed = ordered.iloc[feature_indices].copy()
    compressed["feature_point_order"] = np.arange(len(compressed))
    compressed["num_original_points"] = len(ordered)
    compressed["num_feature_points"] = len(compressed)
    compressed["compression_ratio"] = len(compressed) / max(len(ordered), 1)
    return compressed


def build_mdl_compressed_trajectories(frame: pd.DataFrame, cost_advantage: float) -> pd.DataFrame:
    compressed_groups: list[pd.DataFrame] = []
    for index, (_, group) in enumerate(frame.groupby("trajectory_id", sort=False), start=1):
        compressed_groups.append(compress_trajectory_group(group, cost_advantage=cost_advantage))
        if index % 500 == 0:
            LOGGER.info("MDL compressed %s trajectories", index)
    compressed = pd.concat(compressed_groups, ignore_index=True) if compressed_groups else frame.iloc[0:0].copy()
    compressed = compressed.sort_values(["trajectory_id", "BaseDateTime"], kind="stable").reset_index(drop=True)
    return compressed


def add_projected_coordinates(frame: pd.DataFrame, bbox: BBox) -> pd.DataFrame:
    projected = frame.copy()
    reference_lon = (bbox.min_lon + bbox.max_lon) / 2.0
    reference_lat = (bbox.min_lat + bbox.max_lat) / 2.0
    x_m, y_m = project_lon_lat_to_local_xy(
        lon=projected["LON"].to_numpy(dtype=float),
        lat=projected["LAT"].to_numpy(dtype=float),
        reference_lon=reference_lon,
        reference_lat=reference_lat,
    )
    projected["x_m"] = x_m
    projected["y_m"] = y_m
    projected["trajectory_type_group"] = projected["VesselType"].apply(classify_vessel_type_group)
    return projected


def summarize_trajectory_group(group: pd.DataFrame) -> dict[str, Any]:
    ordered = group.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
    diffs = ordered[["x_m", "y_m"]].diff().to_numpy(dtype=float)
    step_lengths = np.linalg.norm(np.nan_to_num(diffs[1:], nan=0.0), axis=1) if len(ordered) > 1 else np.array([], dtype=float)
    duration_minutes = (
        float((ordered["BaseDateTime"].iloc[-1] - ordered["BaseDateTime"].iloc[0]).total_seconds() / 60.0)
        if len(ordered) > 1
        else 0.0
    )
    mean_heading = circular_mean_degrees(ordered["COG"].to_numpy(dtype=float))
    return {
        "trajectory_id": str(ordered["trajectory_id"].iloc[0]),
        "MMSI": int(ordered["MMSI"].iloc[0]),
        "trajectory_type_group": str(ordered["trajectory_type_group"].iloc[0]),
        "VesselType": ordered["VesselType"].iloc[0],
        "num_points": int(len(ordered)),
        "num_observed_points": int((~ordered["is_interpolated"]).sum()),
        "compression_ratio": float(ordered["compression_ratio"].iloc[0]) if "compression_ratio" in ordered.columns else float("nan"),
        "start_time": ordered["BaseDateTime"].iloc[0],
        "end_time": ordered["BaseDateTime"].iloc[-1],
        "duration_minutes": duration_minutes,
        "start_lon": float(ordered["LON"].iloc[0]),
        "start_lat": float(ordered["LAT"].iloc[0]),
        "end_lon": float(ordered["LON"].iloc[-1]),
        "end_lat": float(ordered["LAT"].iloc[-1]),
        "start_x_m": float(ordered["x_m"].iloc[0]),
        "start_y_m": float(ordered["y_m"].iloc[0]),
        "end_x_m": float(ordered["x_m"].iloc[-1]),
        "end_y_m": float(ordered["y_m"].iloc[-1]),
        "path_length_m": float(step_lengths.sum()),
        "net_displacement_m": float(
            np.linalg.norm(
                ordered[["x_m", "y_m"]].iloc[-1].to_numpy(dtype=float) - ordered[["x_m", "y_m"]].iloc[0].to_numpy(dtype=float)
            )
        ),
        "mean_sog": float(ordered["SOG"].mean()),
        "mean_cog_deg": mean_heading,
        "source_date_start": str(ordered["source_date"].iloc[0]),
        "source_date_end": str(ordered["source_date"].iloc[-1]),
    }


def build_trajectory_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    records = [summarize_trajectory_group(group) for _, group in frame.groupby("trajectory_id", sort=False)]
    return pd.DataFrame(records).sort_values("trajectory_id", kind="stable").reset_index(drop=True)


def generate_candidate_pairs(summaries: pd.DataFrame, config: PaperMethodConfig) -> pd.DataFrame:
    if summaries.empty:
        return pd.DataFrame(
            columns=[
                "trajectory_id_left",
                "trajectory_id_right",
                "trajectory_type_group",
                "start_distance_m",
                "end_distance_m",
                "duration_ratio",
                "path_length_ratio",
                "mean_heading_diff_deg",
            ]
        )

    table = summaries.reset_index(drop=True).copy()
    cell_size = config.grid_cell_size_m
    neighbor_span = max(1, int(math.ceil(config.start_radius_m / cell_size)))
    table["start_cell_x"] = np.floor(table["start_x_m"] / cell_size).astype(int)
    table["start_cell_y"] = np.floor(table["start_y_m"] / cell_size).astype(int)

    candidate_index: dict[tuple[str, int, int], list[int]] = {}
    for idx, row in table.iterrows():
        type_group = row["trajectory_type_group"] if config.require_same_type_group else "ALL"
        key = (str(type_group), int(row["start_cell_x"]), int(row["start_cell_y"]))
        candidate_index.setdefault(key, []).append(int(idx))

    records: list[dict[str, Any]] = []
    start_xy = table[["start_x_m", "start_y_m"]].to_numpy(dtype=float)
    end_xy = table[["end_x_m", "end_y_m"]].to_numpy(dtype=float)

    for idx, row in table.iterrows():
        type_group = row["trajectory_type_group"] if config.require_same_type_group else "ALL"
        neighbor_ids: list[int] = []
        for dx in range(-neighbor_span, neighbor_span + 1):
            for dy in range(-neighbor_span, neighbor_span + 1):
                neighbor_ids.extend(
                    candidate_index.get(
                        (str(type_group), int(row["start_cell_x"]) + dx, int(row["start_cell_y"]) + dy),
                        [],
                    )
                )

        for neighbor_idx in neighbor_ids:
            if neighbor_idx <= idx:
                continue

            start_distance = float(np.linalg.norm(start_xy[idx] - start_xy[neighbor_idx]))
            if start_distance > config.start_radius_m:
                continue

            end_distance = float(np.linalg.norm(end_xy[idx] - end_xy[neighbor_idx]))
            if end_distance > config.end_radius_m:
                continue

            duration_left = max(float(row["duration_minutes"]), 1.0)
            duration_right = max(float(table.at[neighbor_idx, "duration_minutes"]), 1.0)
            duration_ratio = max(duration_left, duration_right) / min(duration_left, duration_right)
            if duration_ratio > config.duration_ratio_max:
                continue

            path_left = max(float(row["path_length_m"]), 1.0)
            path_right = max(float(table.at[neighbor_idx, "path_length_m"]), 1.0)
            path_ratio = max(path_left, path_right) / min(path_left, path_right)
            if path_ratio > config.path_length_ratio_max:
                continue

            heading_diff = circular_abs_diff_degrees(
                float(row["mean_cog_deg"]),
                float(table.at[neighbor_idx, "mean_cog_deg"]),
            )
            if heading_diff > config.mean_heading_diff_max_deg:
                continue

            records.append(
                {
                    "trajectory_id_left": str(row["trajectory_id"]),
                    "trajectory_id_right": str(table.at[neighbor_idx, "trajectory_id"]),
                    "trajectory_type_group": str(row["trajectory_type_group"]),
                    "start_distance_m": start_distance,
                    "end_distance_m": end_distance,
                    "duration_ratio": duration_ratio,
                    "path_length_ratio": path_ratio,
                    "mean_heading_diff_deg": heading_diff,
                }
            )

    return pd.DataFrame(records).sort_values(
        ["trajectory_type_group", "trajectory_id_left", "trajectory_id_right"],
        kind="stable",
    ).reset_index(drop=True)


def build_stage1_summary(
    original_frame: pd.DataFrame,
    compressed_frame: pd.DataFrame,
    summaries: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    config: PaperMethodConfig,
) -> dict[str, Any]:
    compression_by_traj = compressed_frame.groupby("trajectory_id").size() / original_frame.groupby("trajectory_id").size()
    candidate_counts = (
        pd.concat(
            [
                candidate_pairs["trajectory_id_left"],
                candidate_pairs["trajectory_id_right"],
            ],
            ignore_index=True,
        ).value_counts()
        if not candidate_pairs.empty
        else pd.Series(dtype="int64")
    )
    return {
        "paper_method_config": _json_safe_value(asdict(config)),
        "num_trajectories": int(summaries.shape[0]),
        "num_unique_mmsi": int(original_frame["MMSI"].nunique()),
        "num_original_points": int(original_frame.shape[0]),
        "num_mdl_feature_points": int(compressed_frame.shape[0]),
        "overall_compression_ratio": float(compressed_frame.shape[0] / max(original_frame.shape[0], 1)),
        "median_trajectory_compression_ratio": float(compression_by_traj.median()),
        "mean_trajectory_compression_ratio": float(compression_by_traj.mean()),
        "num_candidate_pairs": int(candidate_pairs.shape[0]),
        "mean_candidate_pairs_per_trajectory": float(candidate_counts.mean()) if not candidate_counts.empty else 0.0,
        "median_candidate_pairs_per_trajectory": float(candidate_counts.median()) if not candidate_counts.empty else 0.0,
        "max_candidate_pairs_for_single_trajectory": int(candidate_counts.max()) if not candidate_counts.empty else 0,
        "trajectory_type_group_counts": summaries["trajectory_type_group"].value_counts().to_dict(),
    }


def write_stage1_report(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# Paper Method Stage 1 Summary",
        "",
        "## Counts",
        "",
        f"- Trajectories: {summary['num_trajectories']}",
        f"- Unique MMSI: {summary['num_unique_mmsi']}",
        f"- Original point rows: {summary['num_original_points']}",
        f"- MDL feature points: {summary['num_mdl_feature_points']}",
        f"- Overall compression ratio: {summary['overall_compression_ratio']:.4f}",
        f"- Median trajectory compression ratio: {summary['median_trajectory_compression_ratio']:.4f}",
        f"- Mean trajectory compression ratio: {summary['mean_trajectory_compression_ratio']:.4f}",
        f"- Candidate DTW pairs: {summary['num_candidate_pairs']}",
        f"- Mean candidate pairs per trajectory: {summary['mean_candidate_pairs_per_trajectory']:.2f}",
        f"- Median candidate pairs per trajectory: {summary['median_candidate_pairs_per_trajectory']:.2f}",
        f"- Max candidate pairs for one trajectory: {summary['max_candidate_pairs_for_single_trajectory']}",
        "",
        "## Trajectory Type Groups",
        "",
        "| Type group | Count |",
        "| --- | ---: |",
    ]
    lines.extend(
        [f"| {group} | {count} |" for group, count in summary["trajectory_type_group_counts"].items()]
    )
    ensure_directory(output_path.parent)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def prepare_paper_method_stage1(
    trajectories_path: Path,
    output_dir: Path,
    bbox: BBox,
    config: PaperMethodConfig,
    overwrite: bool = False,
) -> dict[str, Path]:
    if not trajectories_path.exists():
        raise FileNotFoundError(f"Processed trajectories not found: {trajectories_path}")

    ensure_directory(output_dir)
    compressed_path = output_dir / "trajectories_mdl.parquet"
    summaries_path = output_dir / "trajectory_summaries.parquet"
    candidate_pairs_path = output_dir / "dtw_candidate_pairs.parquet"
    summary_json_path = output_dir / "paper_method_stage1_summary.json"
    summary_md_path = output_dir / "paper_method_stage1_summary.md"
    if (
        compressed_path.exists()
        and summaries_path.exists()
        and candidate_pairs_path.exists()
        and summary_json_path.exists()
        and summary_md_path.exists()
        and not overwrite
    ):
        LOGGER.info("Using existing paper-method stage 1 outputs in %s", output_dir)
        return {
            "compressed_path": compressed_path,
            "summaries_path": summaries_path,
            "candidate_pairs_path": candidate_pairs_path,
            "summary_json_path": summary_json_path,
            "summary_md_path": summary_md_path,
        }

    original = pd.read_parquet(trajectories_path)
    projected = add_projected_coordinates(original, bbox=bbox)
    compressed = build_mdl_compressed_trajectories(projected, cost_advantage=config.mdl_cost_advantage)
    summaries = build_trajectory_summaries(compressed)
    candidate_pairs = generate_candidate_pairs(summaries, config=config)

    compressed.to_parquet(compressed_path, index=False)
    summaries.to_parquet(summaries_path, index=False)
    candidate_pairs.to_parquet(candidate_pairs_path, index=False)

    summary = build_stage1_summary(
        original_frame=projected,
        compressed_frame=compressed,
        summaries=summaries,
        candidate_pairs=candidate_pairs,
        config=config,
    )
    write_json(summary_json_path, summary)
    write_stage1_report(summary, summary_md_path)
    LOGGER.info("Prepared paper-method stage 1 outputs in %s", output_dir)

    return {
        "compressed_path": compressed_path,
        "summaries_path": summaries_path,
        "candidate_pairs_path": candidate_pairs_path,
        "summary_json_path": summary_json_path,
        "summary_md_path": summary_md_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare phase-1 inputs for the Liu et al. paper method.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--trajectories-path", type=Path, help="Input processed trajectories parquet.")
    parser.add_argument("--output-dir", type=Path, help="Output directory for paper-method artifacts.")
    parser.add_argument("--mdl-cost-advantage", type=float, help="Additional MDL split margin.")
    parser.add_argument("--start-radius-m", type=float, help="Maximum start-point distance for candidate pairs.")
    parser.add_argument("--end-radius-m", type=float, help="Maximum end-point distance for candidate pairs.")
    parser.add_argument("--grid-cell-size-m", type=float, help="Grid size for start-point candidate indexing.")
    parser.add_argument("--duration-ratio-max", type=float, help="Maximum duration ratio for candidate pairs.")
    parser.add_argument("--path-length-ratio-max", type=float, help="Maximum path-length ratio for candidate pairs.")
    parser.add_argument("--mean-heading-diff-max-deg", type=float, help="Maximum mean COG difference for candidate pairs.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute stage 1 even if outputs already exist.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(
    args: argparse.Namespace,
) -> tuple[Path, Path, BBox, PaperMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None

    trajectories_path = args.trajectories_path or (
        (config.paths.processed_dir if config else Path("data/processed")) / "trajectories_clean.parquet"
    )
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    paper_config = PaperMethodConfig(
        output_dir=output_dir,
        mdl_cost_advantage=args.mdl_cost_advantage if args.mdl_cost_advantage is not None else paper_config.mdl_cost_advantage,
        start_radius_m=args.start_radius_m if args.start_radius_m is not None else paper_config.start_radius_m,
        end_radius_m=args.end_radius_m if args.end_radius_m is not None else paper_config.end_radius_m,
        grid_cell_size_m=args.grid_cell_size_m if args.grid_cell_size_m is not None else paper_config.grid_cell_size_m,
        duration_ratio_max=args.duration_ratio_max if args.duration_ratio_max is not None else paper_config.duration_ratio_max,
        path_length_ratio_max=args.path_length_ratio_max if args.path_length_ratio_max is not None else paper_config.path_length_ratio_max,
        mean_heading_diff_max_deg=(
            args.mean_heading_diff_max_deg
            if args.mean_heading_diff_max_deg is not None
            else paper_config.mean_heading_diff_max_deg
        ),
        require_same_type_group=paper_config.require_same_type_group,
    )

    if config:
        bbox = config.bbox
    else:
        bbox = BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)

    return trajectories_path, output_dir, bbox, paper_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    trajectories_path, output_dir, bbox, config = _resolve_runtime_config(args)
    prepare_paper_method_stage1(
        trajectories_path=trajectories_path,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        overwrite=args.overwrite,
    )
    return 0
