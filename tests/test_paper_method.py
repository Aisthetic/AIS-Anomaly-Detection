from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from noaa_ais_prep.config import PaperMethodConfig
from noaa_ais_prep.paper_method import (
    build_trajectory_summaries,
    circular_abs_diff_degrees,
    compress_trajectory_group,
    generate_candidate_pairs,
)


def _make_trajectory(
    trajectory_id: str,
    points: list[tuple[float, float]],
    vessel_type: float,
    cog: float = 90.0,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx, (x_m, y_m) in enumerate(points):
        rows.append(
            {
                "trajectory_id": trajectory_id,
                "MMSI": 100000000 + hash(trajectory_id) % 1000,
                "BaseDateTime": pd.Timestamp("2022-06-01T00:00:00Z") + pd.Timedelta(minutes=idx),
                "LAT": 40.5 + y_m / 111_000.0,
                "LON": -74.0 + x_m / 85_000.0,
                "SOG": 10.0,
                "COG": cog,
                "Heading": cog,
                "VesselName": "TEST",
                "VesselType": vessel_type,
                "Status": 0.0,
                "Length": 100.0,
                "Width": 20.0,
                "Draft": 7.0,
                "is_interpolated": False,
                "time_gap_minutes_before": 1.0 if idx else 0.0,
                "source_date": "2022-06-01",
                "x_m": x_m,
                "y_m": y_m,
                "trajectory_type_group": "Cargo",
                "compression_ratio": 1.0,
            }
        )
    return pd.DataFrame(rows)


def test_mdl_compression_keeps_turning_point() -> None:
    group = _make_trajectory(
        "turn",
        points=[(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (20.0, 20.0)],
        vessel_type=70.0,
    )
    compressed = compress_trajectory_group(group, cost_advantage=0.0)
    kept_points = list(zip(compressed["x_m"], compressed["y_m"]))
    assert kept_points[0] == (0.0, 0.0)
    assert kept_points[-1] == (20.0, 20.0)
    assert (20.0, 0.0) in kept_points


def test_candidate_pair_pruning_keeps_close_similar_routes() -> None:
    left = _make_trajectory("left", points=[(0.0, 0.0), (100.0, 0.0), (200.0, 0.0)], vessel_type=70.0, cog=90.0)
    right = _make_trajectory("right", points=[(50.0, 20.0), (150.0, 20.0), (250.0, 20.0)], vessel_type=70.0, cog=92.0)
    far = _make_trajectory("far", points=[(5000.0, 0.0), (5100.0, 0.0), (5200.0, 0.0)], vessel_type=70.0, cog=90.0)

    combined = pd.concat([left, right, far], ignore_index=True)
    summaries = build_trajectory_summaries(combined)
    config = PaperMethodConfig(
        output_dir=Path("data/processed/paper_method"),
        start_radius_m=500.0,
        end_radius_m=500.0,
        grid_cell_size_m=250.0,
        duration_ratio_max=2.0,
        path_length_ratio_max=2.0,
        mean_heading_diff_max_deg=10.0,
    )
    candidates = generate_candidate_pairs(summaries, config=config)
    pairs = set(zip(candidates["trajectory_id_left"], candidates["trajectory_id_right"]))
    assert ("left", "right") in pairs
    assert ("left", "far") not in pairs
    assert ("right", "far") not in pairs


def test_circular_abs_diff_wraps_around_zero() -> None:
    assert circular_abs_diff_degrees(350.0, 10.0) == pytest.approx(20.0)
