from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.land_mask import LandCrossingChecker
from noaa_ais_prep.utils import FINAL_TRAJECTORY_COLUMNS

LOGGER = logging.getLogger(__name__)

CONTINUOUS_COLUMNS = ["LAT", "LON", "SOG"]
METADATA_FILL_COLUMNS = ["Heading", "VesselName", "VesselType", "Status", "Length", "Width", "Draft"]


def split_trajectory_on_gap(
    frame: pd.DataFrame,
    max_gap_minutes: int = 10,
    land_checker: LandCrossingChecker | None = None,
) -> list[pd.DataFrame]:
    ordered = frame.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
    gaps = ordered["BaseDateTime"].diff().dt.total_seconds().div(60).fillna(0.0)
    breakpoints = gaps.gt(max_gap_minutes).to_numpy(dtype=bool)

    if land_checker is not None and len(ordered) > 1:
        gap_values = gaps.to_numpy(dtype=float)
        lons = ordered["LON"].to_numpy(dtype=float)
        lats = ordered["LAT"].to_numpy(dtype=float)
        candidate_mask = ~breakpoints[1:]
        if candidate_mask.any():
            candidate_indices = np.nonzero(candidate_mask)[0] + 1
            if hasattr(land_checker, "segments_cross_land"):
                crosses_land = land_checker.segments_cross_land(
                    start_lon=lons[candidate_indices - 1],
                    start_lat=lats[candidate_indices - 1],
                    end_lon=lons[candidate_indices],
                    end_lat=lats[candidate_indices],
                )
            else:
                crosses_land = [
                    land_checker.segment_crosses_land(start_lon, start_lat, end_lon, end_lat)
                    for start_lon, start_lat, end_lon, end_lat in zip(
                        lons[candidate_indices - 1],
                        lats[candidate_indices - 1],
                        lons[candidate_indices],
                        lats[candidate_indices],
                    )
                ]
            breakpoints[candidate_indices] = np.asarray(crosses_land, dtype=bool)

    segment_ids = pd.Series(breakpoints).cumsum()
    return [segment.copy() for _, segment in ordered.groupby(segment_ids, sort=False)]


def circular_interpolate_cog(series: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    observed = series.dropna()
    if observed.empty:
        return pd.Series(np.nan, index=target_index)

    radians = np.deg2rad(observed.astype(float))
    sin_series = pd.Series(np.sin(radians), index=observed.index).reindex(target_index)
    cos_series = pd.Series(np.cos(radians), index=observed.index).reindex(target_index)

    sin_interp = sin_series.interpolate(method="time", limit_direction="both")
    cos_interp = cos_series.interpolate(method="time", limit_direction="both")

    angles = (np.rad2deg(np.arctan2(sin_interp, cos_interp)) + 360.0) % 360.0
    return pd.Series(angles, index=target_index)


def align_segment_to_minute_bins(segment: pd.DataFrame) -> pd.DataFrame:
    ordered = segment.sort_values("BaseDateTime", kind="stable").reset_index(drop=True).copy()
    aligned_time = ordered["BaseDateTime"].dt.round("1min")
    offset_seconds = (ordered["BaseDateTime"] - aligned_time).abs().dt.total_seconds()
    ordered["_aligned_time"] = aligned_time
    ordered["_offset_seconds"] = offset_seconds
    ordered = ordered.sort_values(
        ["_aligned_time", "_offset_seconds", "BaseDateTime"],
        kind="stable",
    )
    ordered = ordered.drop_duplicates(subset=["_aligned_time"], keep="first")
    ordered = ordered.sort_values("_aligned_time", kind="stable").reset_index(drop=True)
    ordered["BaseDateTime"] = ordered["_aligned_time"]
    return ordered.drop(columns=["_aligned_time", "_offset_seconds"])


def interpolate_segment_to_minute(segment: pd.DataFrame, trajectory_id: str) -> pd.DataFrame:
    ordered = align_segment_to_minute_bins(segment)
    observed_index = pd.DatetimeIndex(ordered["BaseDateTime"])
    full_index = pd.date_range(
        start=observed_index.min(),
        end=observed_index.max(),
        freq="1min",
        tz="UTC",
        name="BaseDateTime",
    )

    expanded = ordered.set_index("BaseDateTime").reindex(full_index)
    observed_mask = expanded.index.isin(observed_index)

    for column in CONTINUOUS_COLUMNS:
        expanded[column] = expanded[column].interpolate(method="time", limit_direction="both")

    expanded["COG"] = circular_interpolate_cog(ordered.set_index("BaseDateTime")["COG"], full_index)

    for column in METADATA_FILL_COLUMNS:
        if column in expanded.columns:
            expanded[column] = expanded[column].ffill().bfill()

    expanded["MMSI"] = int(ordered["MMSI"].iloc[0])
    expanded["trajectory_id"] = trajectory_id
    expanded["is_interpolated"] = ~observed_mask
    expanded["time_gap_minutes_before"] = (
        pd.Series(expanded.index, index=expanded.index).diff().dt.total_seconds().div(60).fillna(0.0).to_numpy()
    )
    expanded["source_date"] = expanded.index.strftime("%Y-%m-%d")

    interpolated = expanded.reset_index()[FINAL_TRAJECTORY_COLUMNS]
    interpolated["MMSI"] = interpolated["MMSI"].astype("int64")
    interpolated["is_interpolated"] = interpolated["is_interpolated"].astype(bool)
    return interpolated


def filter_short_trajectories(frame: pd.DataFrame, min_points: int = 100) -> pd.DataFrame:
    lengths = frame.groupby("trajectory_id").size()
    keep_ids = lengths[lengths > min_points].index
    return frame.loc[frame["trajectory_id"].isin(keep_ids)].copy()


def build_trajectories(
    cleaned_points: pd.DataFrame,
    max_gap_minutes: int = 10,
    min_points: int = 100,
    land_checker: LandCrossingChecker | None = None,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    trajectory_frames: list[pd.DataFrame] = []
    example_frame: pd.DataFrame | None = None
    candidate_trajectories = 0
    kept_trajectories = 0
    interpolated_points = 0
    land_crossing_splits = 0

    for mmsi, vessel_points in cleaned_points.groupby("MMSI", sort=True):
        ordered = vessel_points.sort_values("BaseDateTime", kind="stable").reset_index(drop=True)
        gaps = ordered["BaseDateTime"].diff().dt.total_seconds().div(60).fillna(0.0)
        base_breaks = gaps.gt(max_gap_minutes).sum()
        segments = split_trajectory_on_gap(
            ordered,
            max_gap_minutes=max_gap_minutes,
            land_checker=land_checker,
        )
        land_crossing_splits += max(len(segments) - 1 - int(base_breaks), 0)
        for subtrajectory_index, segment in enumerate(segments):
            if segment.empty:
                continue

            trajectory_id = f"{int(mmsi)}_{subtrajectory_index}"
            interpolated = interpolate_segment_to_minute(segment, trajectory_id=trajectory_id)
            candidate_trajectories += 1

            if example_frame is None and interpolated["is_interpolated"].any():
                before = segment.copy()
                before["trajectory_id"] = trajectory_id
                before["is_interpolated"] = False
                before["stage"] = "before"
                after = interpolated.copy()
                after["stage"] = "after"
                example_columns = ["stage", "trajectory_id", "MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "is_interpolated"]
                example_frame = pd.concat([before[example_columns], after[example_columns]], ignore_index=True)

            if len(interpolated) > min_points:
                trajectory_frames.append(interpolated)
                kept_trajectories += 1
                interpolated_points += int(interpolated["is_interpolated"].sum())

    if trajectory_frames:
        trajectories = pd.concat(trajectory_frames, ignore_index=True)
        trajectories = trajectories.sort_values(["MMSI", "trajectory_id", "BaseDateTime"], kind="stable").reset_index(drop=True)
    else:
        trajectories = pd.DataFrame(columns=FINAL_TRAJECTORY_COLUMNS)

    if example_frame is None:
        if trajectory_frames:
            fallback = trajectory_frames[0].copy()
            fallback["stage"] = "after"
            before = fallback.loc[~fallback["is_interpolated"]].copy()
            before["stage"] = "before"
            example_columns = ["stage", "trajectory_id", "MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "is_interpolated"]
            example_frame = pd.concat([before[example_columns], fallback[example_columns]], ignore_index=True)
        else:
            example_frame = pd.DataFrame(
                columns=["stage", "trajectory_id", "MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "is_interpolated"]
            )

    summary = {
        "candidate_trajectories": candidate_trajectories,
        "kept_trajectories": kept_trajectories,
        "num_interpolated_points": interpolated_points,
        "num_land_crossing_splits": land_crossing_splits,
    }
    LOGGER.info("Built %s kept trajectories from %s candidates", kept_trajectories, candidate_trajectories)
    return trajectories, summary, example_frame
