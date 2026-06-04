from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noaa_ais_prep.config import BBox, VaeMethodConfig
from noaa_ais_prep.vae_detection import synthetic_duration_bounds
from noaa_ais_prep.vae_clustering import cluster_latent_embeddings, cluster_vae_latent
from noaa_ais_prep.vae_common import add_vae_features, get_vae_output_paths, normalize_vae_values
from noaa_ais_prep.vae_detection import detect_vae_anomalies
from noaa_ais_prep.vae_reporting import generate_vae_method_report_and_figures
from noaa_ais_prep.vae_training import beta_vae_loss, build_beta_vae_model, train_beta_vae
from noaa_ais_prep.vae_windows import anomaly_window_label, build_vae_windows, valid_window_starts


def _trajectory(
    mmsi: int,
    trajectory_id: str,
    lon_start: float,
    lat_start: float,
    num_points: int = 40,
    cog: float = 90.0,
) -> pd.DataFrame:
    rows = []
    for idx in range(num_points):
        rows.append(
            {
                "trajectory_id": trajectory_id,
                "MMSI": mmsi,
                "BaseDateTime": pd.Timestamp("2022-06-01T00:00:00Z") + pd.Timedelta(minutes=idx),
                "LAT": lat_start,
                "LON": lon_start + idx * 0.0005,
                "SOG": 8.0 + 0.1 * (idx % 3),
                "COG": cog,
                "Heading": cog,
                "VesselName": f"V{mmsi}",
                "VesselType": 70.0,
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


def _make_processed_dir(base_dir: Path) -> Path:
    processed_dir = base_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    train = pd.concat(
        [
            _trajectory(111000001, "111000001_0", -74.10, 40.60),
            _trajectory(111000002, "111000002_0", -74.09, 40.61),
            _trajectory(111000003, "111000003_0", -74.08, 40.62),
            _trajectory(111000004, "111000004_0", -74.07, 40.63),
        ],
        ignore_index=True,
    )
    test = pd.concat(
        [
            _trajectory(222000001, "222000001_0", -74.06, 40.58),
            _trajectory(222000002, "222000002_0", -74.05, 40.59),
        ],
        ignore_index=True,
    )
    train.to_parquet(processed_dir / "train_trajectories.parquet", index=False)
    test.to_parquet(processed_dir / "test_trajectories.parquet", index=False)
    pd.concat([train, test], ignore_index=True).to_parquet(processed_dir / "trajectories_clean.parquet", index=False)
    return processed_dir


def _tiny_config(output_dir: Path) -> VaeMethodConfig:
    return VaeMethodConfig(
        output_dir=output_dir,
        window_length_minutes=6,
        window_stride_minutes=3,
        validation_fraction=0.25,
        latent_dim_candidates=[2],
        beta_candidates=[0.001],
        hidden_dim=16,
        batch_size_cpu=8,
        batch_size_gpu=8,
        max_epochs=1,
        early_stopping_patience=1,
        cluster_min_cluster_size=2,
        cluster_min_samples=2,
        threshold_quantile=0.90,
        beta_warmup_epochs=1,
    )


def test_valid_window_starts_rejects_gaps() -> None:
    times = pd.Series(
        [
            pd.Timestamp("2022-06-01T00:00:00Z"),
            pd.Timestamp("2022-06-01T00:01:00Z"),
            pd.Timestamp("2022-06-01T00:03:00Z"),
            pd.Timestamp("2022-06-01T00:04:00Z"),
        ]
    )
    assert valid_window_starts(times, window_size=3, stride=1) == []


def test_cog_sin_cos_encoding_wraps_zero_boundary() -> None:
    bbox = BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    frame = _trajectory(1, "1_0", -74.0, 40.6, num_points=2)
    frame.loc[0, "COG"] = 359.0
    frame.loc[1, "COG"] = 1.0
    encoded = add_vae_features(frame, bbox=bbox)
    assert encoded["cos_COG"].iloc[0] == pytest.approx(encoded["cos_COG"].iloc[1], abs=1e-3)
    assert encoded["sin_COG"].iloc[0] == pytest.approx(-encoded["sin_COG"].iloc[1], abs=1e-3)


def test_train_only_normalization_uses_given_stats() -> None:
    values = np.asarray([[[5.0, 10.0, 2.0, 0.0, 1.0]]], dtype=np.float32)
    stats = {
        "x_m": {"min": 0.0, "max": 10.0},
        "y_m": {"min": 0.0, "max": 20.0},
        "SOG": {"min": 0.0, "max": 4.0},
        "sin_COG": {"min": -1.0, "max": 1.0},
        "cos_COG": {"min": -1.0, "max": 1.0},
    }
    normalized = normalize_vae_values(values, stats=stats)
    assert normalized[0, 0, :3].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert normalized[0, 0, 3:].tolist() == pytest.approx([0.0, 1.0])


def test_synthetic_duration_bounds_scale_with_window_length() -> None:
    config = _tiny_config(Path("unused"))
    assert synthetic_duration_bounds(config) == (3, 4)

    larger = VaeMethodConfig(window_length_minutes=30)
    assert synthetic_duration_bounds(larger) == (12, 18)


def test_anomaly_window_label_requires_meaningful_coverage() -> None:
    assert not anomaly_window_label(window_size=30, anomaly_point_count=1, min_fraction=1.0 / 3.0)
    assert not anomaly_window_label(window_size=30, anomaly_point_count=9, min_fraction=1.0 / 3.0)
    assert anomaly_window_label(window_size=30, anomaly_point_count=10, min_fraction=1.0 / 3.0)


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_beta_vae_forward_and_loss_shapes() -> None:
    import torch

    config = _tiny_config(Path("unused"))
    model = build_beta_vae_model(config, latent_dim=2)
    inputs = torch.rand(4, config.window_length_minutes, len(config.feature_columns))
    reconstructed, mu, logvar = model(inputs)
    assert reconstructed.shape == inputs.shape
    assert mu.shape == (4, 2)
    assert logvar.shape == (4, 2)
    weights = torch.ones(len(config.feature_columns))
    perfect_loss, _, _ = beta_vae_loss(inputs, inputs, mu, logvar, beta=0.1, weights=weights)
    loss, recon_loss, kl_loss = beta_vae_loss(reconstructed, inputs, mu, logvar, beta=0.1, weights=weights)
    worse_loss, _, _ = beta_vae_loss(inputs + 1.0, inputs, mu, logvar, beta=0.1, weights=weights)
    assert loss.item() >= 0
    assert recon_loss.item() >= 0
    assert kl_loss.item() >= 0
    assert loss.item() >= perfect_loss.item()
    assert worse_loss.item() > perfect_loss.item()


def test_latent_clustering_labels_simple_groups() -> None:
    embeddings = np.asarray([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [20.0, 20.0]], dtype=np.float32)
    labels = cluster_latent_embeddings(embeddings, min_cluster_size=2, min_samples=2)
    assert labels.shape == (5,)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]


@pytest.mark.skipif(__import__("importlib").util.find_spec("torch") is None, reason="PyTorch is not installed")
def test_vae_pipeline_tiny_smoke(tmp_path: Path) -> None:
    processed_dir = _make_processed_dir(tmp_path)
    output_dir = tmp_path / "processed" / "vae_method"
    figures_dir = tmp_path / "figures"
    bbox = BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    config = _tiny_config(output_dir)

    build_vae_windows(processed_dir=processed_dir, output_dir=output_dir, bbox=bbox, config=config, overwrite=True)
    train_beta_vae(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        device_name="cpu",
        overwrite=True,
    )
    cluster_vae_latent(output_dir=output_dir, config=config, device_name="cpu", overwrite=True)
    detect_vae_anomalies(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        device_name="cpu",
        overwrite=True,
    )
    generate_vae_method_report_and_figures(
        processed_dir=processed_dir,
        output_dir=output_dir,
        figures_dir=figures_dir,
        bbox=bbox,
    )

    paths = get_vae_output_paths(output_dir)
    assert paths["best_model_path"].exists()
    assert paths["clusters_path"].exists()
    assert paths["synthetic_test_evaluation_path"].exists()
    assert paths["report_path"].exists()
