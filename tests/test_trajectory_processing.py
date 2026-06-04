from __future__ import annotations

import pandas as pd
import pytest

from noaa_ais_prep.splitting import split_by_mmsi
from noaa_ais_prep.trajectory import (
    filter_short_trajectories,
    interpolate_segment_to_minute,
    split_trajectory_on_gap,
)


def _make_segment(
    mmsi: int,
    timestamps: list[str],
    cogs: list[float] | None = None,
) -> pd.DataFrame:
    cogs = cogs or [90.0] * len(timestamps)
    return pd.DataFrame(
        {
            "MMSI": [mmsi] * len(timestamps),
            "BaseDateTime": pd.to_datetime(timestamps, utc=True),
            "LAT": [40.0 + index * 0.01 for index in range(len(timestamps))],
            "LON": [-74.0 + index * 0.01 for index in range(len(timestamps))],
            "SOG": [10.0 + index for index in range(len(timestamps))],
            "COG": cogs,
            "Heading": [90.0] * len(timestamps),
            "VesselName": ["TEST"] * len(timestamps),
            "VesselType": [70] * len(timestamps),
            "Status": [0] * len(timestamps),
            "Length": [100.0] * len(timestamps),
            "Width": [20.0] * len(timestamps),
            "Draft": [7.5] * len(timestamps),
            "source_date": ["2022-06-01"] * len(timestamps),
        }
    )


def test_split_trajectory_on_gap_creates_new_segment_after_ten_minutes() -> None:
    frame = _make_segment(
        111_000_111,
        ["2022-06-01T00:00:00Z", "2022-06-01T00:05:00Z", "2022-06-01T00:17:00Z"],
    )
    segments = split_trajectory_on_gap(frame, max_gap_minutes=10)
    assert len(segments) == 2
    assert len(segments[0]) == 2
    assert len(segments[1]) == 1


def test_split_trajectory_on_land_crossing_creates_new_segment() -> None:
    class DummyLandChecker:
        def segment_crosses_land(self, start_lon: float, start_lat: float, end_lon: float, end_lat: float) -> bool:
            return start_lon < -73.995 and end_lon > -73.995

    frame = _make_segment(
        111_000_111,
        ["2022-06-01T00:00:00Z", "2022-06-01T00:04:00Z", "2022-06-01T00:05:00Z"],
    )
    frame.loc[:, "LON"] = [-74.01, -73.98, -73.97]
    segments = split_trajectory_on_gap(frame, max_gap_minutes=10, land_checker=DummyLandChecker())
    assert len(segments) == 2
    assert len(segments[0]) == 1
    assert len(segments[1]) == 2


def test_interpolate_segment_to_minute_fills_missing_minutes() -> None:
    frame = _make_segment(
        111_000_111,
        ["2022-06-01T00:00:00Z", "2022-06-01T00:03:00Z"],
        cogs=[90.0, 90.0],
    )
    interpolated = interpolate_segment_to_minute(frame, trajectory_id="111_000_111_0")
    assert len(interpolated) == 4
    assert interpolated["BaseDateTime"].diff().dt.total_seconds().dropna().eq(60).all()
    assert int(interpolated["is_interpolated"].sum()) == 2
    assert interpolated.iloc[1]["LAT"] == pytest.approx(40.0033333333)
    assert interpolated.iloc[2]["LON"] == pytest.approx(-73.9933333333)


def test_interpolate_segment_to_minute_preserves_off_minute_observations() -> None:
    frame = _make_segment(
        111_000_111,
        ["2022-06-01T00:00:12Z", "2022-06-01T00:01:21Z", "2022-06-01T00:02:31Z"],
        cogs=[90.0, 95.0, 100.0],
    )
    interpolated = interpolate_segment_to_minute(frame, trajectory_id="111_000_111_0")
    assert interpolated["BaseDateTime"].dt.strftime("%H:%M:%S").tolist() == ["00:00:00", "00:01:00", "00:02:00", "00:03:00"]
    assert interpolated["is_interpolated"].tolist() == [False, False, True, False]
    assert interpolated.iloc[0]["LAT"] == pytest.approx(40.0)
    assert interpolated.iloc[1]["LAT"] == pytest.approx(40.01)
    assert interpolated.iloc[3]["LAT"] == pytest.approx(40.02)


def test_circular_cog_interpolation_wraps_across_zero() -> None:
    frame = _make_segment(
        111_000_111,
        ["2022-06-01T00:00:00Z", "2022-06-01T00:02:00Z"],
        cogs=[350.0, 10.0],
    )
    interpolated = interpolate_segment_to_minute(frame, trajectory_id="111_000_111_0")
    midpoint_cog = float(interpolated.iloc[1]["COG"])
    assert midpoint_cog < 20.0 or midpoint_cog > 340.0


def test_filter_short_trajectories_removes_100_points_or_less() -> None:
    short = pd.DataFrame({"trajectory_id": ["short"] * 100, "value": range(100)})
    long = pd.DataFrame({"trajectory_id": ["long"] * 101, "value": range(101)})
    filtered = filter_short_trajectories(pd.concat([short, long], ignore_index=True), min_points=100)
    assert set(filtered["trajectory_id"].unique()) == {"long"}


def test_split_by_mmsi_is_deterministic_and_disjoint() -> None:
    frame = pd.DataFrame(
        {
            "trajectory_id": [f"{mmsi}_0" for mmsi in range(100000001, 100000011)],
            "MMSI": list(range(100000001, 100000011)),
            "BaseDateTime": pd.to_datetime(["2022-06-01T00:00:00Z"] * 10, utc=True),
            "LAT": [40.0] * 10,
            "LON": [-74.0] * 10,
            "SOG": [10.0] * 10,
            "COG": [90.0] * 10,
            "Heading": [90.0] * 10,
            "VesselName": ["TEST"] * 10,
            "VesselType": [70] * 10,
            "Status": [0] * 10,
            "Length": [100.0] * 10,
            "Width": [20.0] * 10,
            "Draft": [7.5] * 10,
            "is_interpolated": [False] * 10,
            "time_gap_minutes_before": [0.0] * 10,
            "source_date": ["2022-06-01"] * 10,
        }
    )
    train_a, test_a, split_a = split_by_mmsi(frame, train_fraction=0.8, random_seed=42)
    train_b, test_b, split_b = split_by_mmsi(frame, train_fraction=0.8, random_seed=42)

    assert split_a.equals(split_b)
    assert set(train_a["MMSI"]).isdisjoint(set(test_a["MMSI"]))
    assert set(train_a["MMSI"]) == set(train_b["MMSI"])
    assert set(test_a["MMSI"]) == set(test_b["MMSI"])
