from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noaa_ais_prep.config import (
    BBox,
    PaperMethodConfig,
    PaperMethodTuningConfig,
    PaperMethodTuningSearchSpace,
    PathsConfig,
    PipelineConfig,
    ProcessingConfig,
)
from noaa_ais_prep.paper_clustering import cluster_and_save_trajectories
from noaa_ais_prep.paper_common import calibrate_threshold_values_from_scores
from noaa_ais_prep.paper_detection import (
    build_real_anomaly_scores,
    calibrate_detection_thresholds,
    evaluate_synthetic_anomalies,
)
from noaa_ais_prep.paper_dtw import compute_and_save_dtw_distances
from noaa_ais_prep.paper_method import prepare_paper_method_stage1
from noaa_ais_prep.paper_sequences import extract_normal_trajectory_corpus
from noaa_ais_prep.paper_training import train_model
from noaa_ais_prep.paper_tuning import (
    _select_stage_a_cluster_records,
    choose_winning_run,
    tune_paper_method,
    validate_tuning_config,
)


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


def _make_tiny_pipeline_config(base_dir: Path) -> PipelineConfig:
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
    frame.to_parquet(processed_dir / "trajectories_clean.parquet", index=False)

    tuning_search = PaperMethodTuningSearchSpace(
        dbscan_min_samples=[4],
        dbscan_eps_quantile=[0.90],
        dbscan_eps_fallback_quantile=[0.95],
        d_model=[32, 64],
        nhead=[2],
        num_encoder_layers=[1],
        dim_feedforward=[64],
        dropout=[0.0],
        learning_rate=[1e-3],
        weight_decay=[0.0],
        early_stopping_patience=[1],
        batch_size_gpu=[],
    )
    tuning = PaperMethodTuningConfig(
        enabled=True,
        output_root=processed_dir / "paper_method_runs",
        max_runs=2,
        stage_a_top_k=1,
        search_space=tuning_search,
    )
    paper_config = PaperMethodConfig(
        output_dir=paper_output_dir,
        dtw_workers=1,
        dbscan_min_samples=4,
        max_epochs=1,
        early_stopping_patience=1,
        batch_size_cpu=8,
        batch_size_gpu=8,
        tuning=tuning,
    )
    return PipelineConfig(
        experiment_name="tiny",
        region_name="tiny",
        start_date=date(2022, 6, 1),
        end_date=date(2022, 6, 1),
        year=2022,
        download_url_pattern="",
        bbox=bbox,
        processing=ProcessingConfig(sequence_length=10, train_fraction=0.8),
        paths=PathsConfig(
            raw_dir=base_dir / "raw",
            interim_dir=base_dir / "interim",
            processed_dir=processed_dir,
            figures_dir=base_dir / "figures",
        ),
        paper_method=paper_config,
    )


def test_calibrate_threshold_values_from_scores_is_deterministic_and_respects_floors() -> None:
    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"))
    scored = pd.DataFrame(
        {
            "position_error_m": [100.0, 200.0, 260.0, 400.0],
            "course_error_deg": [1.0, 4.0, 8.0, 12.0],
            "speed_error_knots": [0.1, 0.4, 0.8, 1.2],
            "predicted_SOG": [0.5, 2.0, 5.0, 10.0],
        }
    )
    first = calibrate_threshold_values_from_scores(scored=scored, config=config)
    second = calibrate_threshold_values_from_scores(scored=scored, config=config)
    assert first == second
    assert first["position_warning_m"] >= 150.0
    assert first["position_alert_m"] >= 250.0
    assert first["course_error_threshold_deg"] >= 5.0
    assert first["speed_error_floor_knots"] >= 0.3
    assert first["speed_error_fraction"] >= 0.03


def test_validate_tuning_config_rejects_invalid_d_model_nhead() -> None:
    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"))
    bad_search = replace(config.tuning.search_space, d_model=[30], nhead=[8])
    bad_tuning = replace(config.tuning, search_space=bad_search)
    bad_config = replace(config, tuning=bad_tuning)
    with pytest.raises(ValueError, match="divisible"):
        validate_tuning_config(bad_config)


def test_choose_winning_run_uses_utility_then_tiebreakers() -> None:
    baseline = {
        "cluster_summary": {"clustered_fraction": 0.75},
        "utility": 0.20,
    }
    runs = [
        {
            "run_id": "a",
            "status": "completed",
            "utility": 0.30,
            "false_positive_rate": 0.10,
            "training_summary": {"best_val_loss": 0.02},
            "real_summary": {"mean_position_error_m": 200.0},
            "cluster_summary": {"clustered_fraction": 0.74},
        },
        {
            "run_id": "b",
            "status": "completed",
            "utility": 0.30,
            "false_positive_rate": 0.08,
            "training_summary": {"best_val_loss": 0.03},
            "real_summary": {"mean_position_error_m": 300.0},
            "cluster_summary": {"clustered_fraction": 0.74},
        },
    ]
    tuning = PaperMethodTuningConfig()
    winner = choose_winning_run(completed_runs=runs, baseline_manifest=baseline, tuning=tuning)
    assert winner["run_id"] == "b"


def test_stage_a_selection_keeps_baseline_cluster_record() -> None:
    config = PaperMethodConfig(output_dir=Path("data/processed/paper_method"))
    config = replace(config, tuning=replace(config.tuning, stage_a_top_k=1))
    records = [
        {
            "run_id": "top_candidate",
            "dbscan_min_samples": 3,
            "dbscan_eps_quantile": 0.95,
            "dbscan_eps_fallback_quantile": 0.95,
            "clustered_fraction": 0.83,
        },
        {
            "run_id": "baseline_candidate",
            "dbscan_min_samples": config.dbscan_min_samples,
            "dbscan_eps_quantile": config.dbscan_eps_quantile,
            "dbscan_eps_fallback_quantile": config.dbscan_eps_fallback_quantile,
            "clustered_fraction": 0.76,
        },
    ]
    selected = _select_stage_a_cluster_records(records, config)
    assert [record["run_id"] for record in selected] == ["top_candidate", "baseline_candidate"]


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="PyTorch is not installed in this environment")
def test_tune_paper_method_smoke_promotes_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _make_tiny_pipeline_config(tmp_path)
    official_output_dir = config.paper_method.output_dir

    prepare_paper_method_stage1(
        trajectories_path=config.paths.processed_dir / "trajectories_clean.parquet",
        output_dir=official_output_dir,
        bbox=config.bbox,
        config=config.paper_method,
        overwrite=True,
    )
    compute_and_save_dtw_distances(output_dir=official_output_dir, bbox=config.bbox, config=config.paper_method, overwrite=True)
    cluster_and_save_trajectories(output_dir=official_output_dir, config=config.paper_method, overwrite=True)
    extract_normal_trajectory_corpus(
        processed_dir=config.paths.processed_dir,
        output_dir=official_output_dir,
        train_fraction=config.processing.train_fraction,
        sequence_length=config.processing.sequence_length,
        validation_fraction=config.paper_method.transformer_validation_fraction,
        random_seed=config.paper_method.normal_only_split_seed,
        overwrite=True,
    )
    train_model(output_dir=official_output_dir, config=config.paper_method, device_name="cpu", overwrite=True)
    thresholds = calibrate_detection_thresholds(
        output_dir=official_output_dir,
        bbox=config.bbox,
        config=config.paper_method,
        device_name="cpu",
        overwrite=True,
    )
    build_real_anomaly_scores(
        output_dir=official_output_dir,
        bbox=config.bbox,
        config=config.paper_method,
        device_name="cpu",
        overwrite=True,
        threshold_values=thresholds,
    )
    evaluate_synthetic_anomalies(
        output_dir=official_output_dir,
        bbox=config.bbox,
        config=config.paper_method,
        device_name="cpu",
        overwrite=True,
        threshold_values=thresholds,
    )

    monkeypatch.setattr(
        "noaa_ais_prep.paper_tuning.generate_paper_method_report_and_figures",
        lambda **_: {"report_path": official_output_dir / "paper_method_report.md"},
    )

    result = tune_paper_method(config=config, device="cpu", overwrite=True)
    assert result["winner_manifest"]["status"] == "completed"
    assert result["leaderboard_csv"].exists()
    assert result["comparison_report"].exists()
    assert (config.paper_method.tuning.output_root / "baseline_snapshot").exists()
    assert (official_output_dir / "best_model.pt").exists()
    assert (official_output_dir / "calibrated_thresholds.json").exists()
