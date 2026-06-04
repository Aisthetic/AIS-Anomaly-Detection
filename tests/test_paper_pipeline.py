from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noaa_ais_prep.config import BBox, PaperMethodConfig
from noaa_ais_prep.paper_clustering import cluster_sparse_dtw_distances
from noaa_ais_prep.paper_common import score_prediction_rows
from noaa_ais_prep.paper_detection import inject_anomaly_into_trajectory
from noaa_ais_prep.paper_dtw import dtw_distance
from noaa_ais_prep.paper_method import prepare_paper_method_stage1
from noaa_ais_prep.paper_sequences import extract_normal_trajectory_corpus
from noaa_ais_prep.paper_dtw import compute_and_save_dtw_distances
from noaa_ais_prep.paper_clustering import cluster_and_save_trajectories
from noaa_ais_prep.paper_training import build_model, train_model
from noaa_ais_prep.paper_detection import build_real_anomaly_scores, evaluate_synthetic_anomalies


def _make_trajectory_points(
    mmsi: int,
    trajectory_index: int,
    vessel_type: float,
    lon_start: float,
    lat_start: float,
    lon_step: float,
    lat_step: float,
    num_points: int = 15,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx in range(num_points):
        rows.append(
            {
                "trajectory_id": f"{mmsi}_{trajectory_index}",
                "MMSI": mmsi,
                "BaseDateTime": pd.Timestamp("2022-06-01T00:00:00Z") + pd.Timedelta(minutes=idx),
                "LAT": lat_start + lat_step * idx,
                "LON": lon_start + lon_step * idx,
                "SOG": 10.0 + trajectory_index * 0.1,
                "COG": 90.0,
                "Heading": 90.0,
                "VesselName": f"V{mmsi}",
                "VesselType": vessel_type,
                "Status": 0.0,
                "Length": 100.0,
                "Width": 20.0,
                "Draft": 7.0,
                "is_interpolated": False,
                "time_gap_minutes_before": 0.0 if idx == 0 else 1.0,
                "source_date": "2022-06-01",
            }
        )
    return pd.DataFrame(rows)


def _make_tiny_processed_dataset(base_dir: Path) -> tuple[Path, Path, BBox, PaperMethodConfig]:
    processed_dir = base_dir / "processed"
    paper_output_dir = processed_dir / "paper_method"
    processed_dir.mkdir(parents=True, exist_ok=True)
    bbox = BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)

    trajectories = []
    for index in range(4):
        trajectories.append(
            _make_trajectory_points(
                mmsi=111_000_000 + index,
                trajectory_index=index,
                vessel_type=70.0,
                lon_start=-74.10 + index * 0.001,
                lat_start=40.60 + index * 0.0003,
                lon_step=0.0010,
                lat_step=0.0,
            )
        )
    for index in range(4):
        trajectories.append(
            _make_trajectory_points(
                mmsi=222_000_000 + index,
                trajectory_index=index,
                vessel_type=60.0,
                lon_start=-74.05 + index * 0.001,
                lat_start=40.55 + index * 0.0003,
                lon_step=0.0008,
                lat_step=0.0004,
            )
        )
    frame = pd.concat(trajectories, ignore_index=True)
    trajectories_path = processed_dir / "trajectories_clean.parquet"
    frame.to_parquet(trajectories_path, index=False)

    config = PaperMethodConfig(
        output_dir=paper_output_dir,
        dtw_workers=1,
        dbscan_min_samples=4,
        max_epochs=1,
        early_stopping_patience=1,
        batch_size_cpu=16,
        batch_size_gpu=16,
    )
    return processed_dir, paper_output_dir, bbox, config


def test_dtw_distance_uses_wrapped_cog() -> None:
    left = np.asarray([[0.0, 0.0, 0.0, 350.0]], dtype=float)
    right = np.asarray([[0.0, 0.0, 0.0, 10.0]], dtype=float)
    assert dtw_distance(left, right) == pytest.approx(20.0 / 180.0)


def test_sparse_dbscan_labels_cluster_and_noise() -> None:
    summaries = pd.DataFrame(
        {
            "trajectory_id": ["a", "b", "c", "d", "z"],
            "MMSI": [1, 2, 3, 4, 5],
            "trajectory_type_group": ["Cargo"] * 5,
        }
    )
    distances = pd.DataFrame(
        [
            {"trajectory_id_left": left, "trajectory_id_right": right, "trajectory_type_group": "Cargo", "dtw_distance": 0.1}
            for left in ["a", "b", "c", "d"]
            for right in ["a", "b", "c", "d"]
            if left != right
        ]
    )
    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"), dbscan_min_samples=4)
    clusters, summary = cluster_sparse_dtw_distances(summaries=summaries, distances=distances, config=config)
    assert summary["cluster_count"] == 1
    assert clusters.loc[clusters["trajectory_id"].eq("z"), "is_noise"].iloc[0]
    assert clusters.loc[clusters["trajectory_id"].eq("a"), "cluster_size"].iloc[0] == 4


def test_score_prediction_rows_applies_warning_and_alert_thresholds() -> None:
    frame = pd.DataFrame(
        {
            "trajectory_id": ["t1", "t1", "t1"],
            "MMSI": [1, 1, 1],
            "target_time": ["2022-06-01T00:10:00Z", "2022-06-01T00:11:00Z", "2022-06-01T00:12:00Z"],
            "actual_LON": [-74.0, -74.0, -74.0],
            "actual_LAT": [40.6, 40.6, 40.6],
            "actual_SOG": [10.0, 10.0, 10.0],
            "actual_COG": [90.0, 100.0, 100.0],
            "predicted_LON": [-74.0, -73.9975, -73.9960],
            "predicted_LAT": [40.6, 40.6, 40.6],
            "predicted_SOG": [10.0, 10.0, 10.0],
            "predicted_COG": [90.0, 90.0, 90.0],
        }
    )
    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"))
    scored = score_prediction_rows(frame=frame, bbox=BBox(-74.18, -73.88, 40.48, 40.72), config=config)
    assert scored["anomaly_status"].tolist()[0] == "no_warning"
    assert scored["anomaly_status"].tolist()[1] == "warning"
    assert scored["anomaly_status"].tolist()[2] == "alert"


def test_sequence_build_uses_only_non_noise_trajectories(tmp_path: Path) -> None:
    processed_dir, paper_output_dir, bbox, config = _make_tiny_processed_dataset(tmp_path)
    prepare_paper_method_stage1(
        trajectories_path=processed_dir / "trajectories_clean.parquet",
        output_dir=paper_output_dir,
        bbox=bbox,
        config=config,
    )
    compute_and_save_dtw_distances(output_dir=paper_output_dir, bbox=bbox, config=config, overwrite=True)
    cluster_and_save_trajectories(output_dir=paper_output_dir, config=config, overwrite=True)

    clusters = pd.read_parquet(paper_output_dir / "trajectory_clusters.parquet")
    one_noise_id = clusters.loc[~clusters["is_noise"], "trajectory_id"].astype(str).iloc[0]
    clusters.loc[clusters["trajectory_id"].astype(str).eq(one_noise_id), ["cluster_id", "is_noise", "cluster_size"]] = [None, True, 0]
    clusters.to_parquet(paper_output_dir / "trajectory_clusters.parquet", index=False)

    extract_normal_trajectory_corpus(
        processed_dir=processed_dir,
        output_dir=paper_output_dir,
        train_fraction=0.8,
        sequence_length=10,
        validation_fraction=0.1,
        random_seed=42,
        overwrite=True,
    )
    normal_ids = set(pd.read_parquet(paper_output_dir / "normal_trajectories.parquet")["trajectory_id"].astype(str))
    assert one_noise_id not in normal_ids


def test_synthetic_anomaly_injection_is_deterministic(tmp_path: Path) -> None:
    _, _, bbox, _ = _make_tiny_processed_dataset(tmp_path)
    trajectory = _make_trajectory_points(
        mmsi=999_000_000,
        trajectory_index=0,
        vessel_type=70.0,
        lon_start=-74.1,
        lat_start=40.6,
        lon_step=0.001,
        lat_step=0.0,
        num_points=20,
    )
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)
    injected1 = inject_anomaly_into_trajectory(trajectory=trajectory, bbox=bbox, rng=rng1, scenario_type="course_shift", sequence_length=10)
    injected2 = inject_anomaly_into_trajectory(trajectory=trajectory, bbox=bbox, rng=rng2, scenario_type="course_shift", sequence_length=10)
    pd.testing.assert_frame_equal(injected1, injected2)


def test_synthetic_anomaly_injection_moves_stationary_post_context_segment(tmp_path: Path) -> None:
    _, _, bbox, _ = _make_tiny_processed_dataset(tmp_path)
    trajectory = _make_trajectory_points(
        mmsi=999_000_001,
        trajectory_index=0,
        vessel_type=70.0,
        lon_start=-74.1,
        lat_start=40.6,
        lon_step=0.001,
        lat_step=0.0,
        num_points=20,
    )
    trajectory.loc[10:, "LON"] = trajectory.loc[9, "LON"]
    trajectory.loc[10:, "LAT"] = trajectory.loc[9, "LAT"]
    trajectory.loc[10:, "SOG"] = 0.0

    injected = inject_anomaly_into_trajectory(
        trajectory=trajectory,
        bbox=bbox,
        rng=np.random.default_rng(7),
        scenario_type="course_shift",
        sequence_length=10,
    )

    anomaly_points = injected.loc[injected["is_injected_anomaly"]].sort_values("BaseDateTime")
    assert not anomaly_points.empty
    moved_lon = anomaly_points["LON"].nunique() > 1
    moved_lat = anomaly_points["LAT"].nunique() > 1
    assert moved_lon or moved_lat


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="PyTorch is not installed in this environment")
def test_transformer_model_is_encoder_only_single_step_regressor() -> None:
    import torch

    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"))
    model = build_model(config)
    batch = torch.zeros((3, 10, 4), dtype=torch.float32)
    output = model(batch)
    assert tuple(output.shape) == (3, 4)


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="PyTorch is not installed in this environment")
def test_paper_pipeline_smoke_end_to_end(tmp_path: Path) -> None:
    processed_dir, paper_output_dir, bbox, config = _make_tiny_processed_dataset(tmp_path)
    config = PaperMethodConfig(
        **{
            **config.__dict__,
            "max_epochs": 1,
            "early_stopping_patience": 1,
            "batch_size_cpu": 8,
            "batch_size_gpu": 8,
        }
    )
    prepare_paper_method_stage1(
        trajectories_path=processed_dir / "trajectories_clean.parquet",
        output_dir=paper_output_dir,
        bbox=bbox,
        config=config,
    )
    compute_and_save_dtw_distances(output_dir=paper_output_dir, bbox=bbox, config=config, overwrite=True)
    cluster_and_save_trajectories(output_dir=paper_output_dir, config=config, overwrite=True)
    extract_normal_trajectory_corpus(
        processed_dir=processed_dir,
        output_dir=paper_output_dir,
        train_fraction=0.8,
        sequence_length=10,
        validation_fraction=0.1,
        random_seed=42,
        overwrite=True,
    )
    train_model(output_dir=paper_output_dir, config=config, device_name="cpu", overwrite=True)
    build_real_anomaly_scores(output_dir=paper_output_dir, bbox=bbox, config=config, device_name="cpu", overwrite=True)
    evaluate_synthetic_anomalies(output_dir=paper_output_dir, bbox=bbox, config=config, device_name="cpu", overwrite=True)

    expected = [
        "dtw_distances.parquet",
        "trajectory_clusters.parquet",
        "normal_trajectories.parquet",
        "transformer_train.npz",
        "transformer_test.npz",
        "best_model.pt",
        "training_history.json",
        "real_anomaly_scores.parquet",
        "synthetic_anomalies.parquet",
        "synthetic_detection_results.parquet",
        "synthetic_evaluation.json",
        "manual_review_candidates.parquet",
    ]
    for relative_name in expected:
        assert (paper_output_dir / relative_name).exists()


def test_regression_paper_stages_do_not_write_generic_outputs(tmp_path: Path) -> None:
    processed_dir, paper_output_dir, bbox, config = _make_tiny_processed_dataset(tmp_path)
    prepare_paper_method_stage1(
        trajectories_path=processed_dir / "trajectories_clean.parquet",
        output_dir=paper_output_dir,
        bbox=bbox,
        config=config,
    )
    compute_and_save_dtw_distances(output_dir=paper_output_dir, bbox=bbox, config=config, overwrite=True)
    cluster_and_save_trajectories(output_dir=paper_output_dir, config=config, overwrite=True)

    generic_files = sorted(path.name for path in processed_dir.iterdir() if path.is_file())
    assert generic_files == ["trajectories_clean.parquet"]
    assert (paper_output_dir / "dtw_distances.parquet").exists()
    assert (paper_output_dir / "trajectory_clusters.parquet").exists()
