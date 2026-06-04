from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BBox:
    min_lon: float
    max_lon: float
    min_lat: float
    max_lat: float


@dataclass(frozen=True)
class ProcessingConfig:
    chunk_size: int = 100_000
    max_sog_knots: float = 60.0
    max_gap_minutes: int = 10
    min_subtrajectory_points: int = 100
    sequence_length: int = 10
    train_fraction: float = 0.8
    random_seed: int = 42
    filter_land_crossings: bool = False
    land_mask_geojson_url: str = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_land.geojson"
    land_mask_cache_path: str = "data/external/ne_10m_land.geojson"


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    figures_dir: Path


@dataclass(frozen=True)
class PaperMethodConfig:
    output_dir: Path
    dtw_feature_columns: list[str] = field(default_factory=lambda: ["x_m", "y_m", "SOG", "COG"])
    dtw_normalization: str = "minmax_global"
    dtw_cog_mode: str = "wrapped_degrees"
    dtw_window: int | None = None
    dtw_workers: int | None = None
    mdl_cost_advantage: float = 0.0
    start_radius_m: float = 3000.0
    end_radius_m: float = 3000.0
    grid_cell_size_m: float = 2000.0
    duration_ratio_max: float = 3.0
    path_length_ratio_max: float = 3.0
    mean_heading_diff_max_deg: float = 45.0
    require_same_type_group: bool = True
    dbscan_min_samples: int = 4
    dbscan_eps_quantile: float = 0.90
    dbscan_eps_fallback_quantile: float = 0.95
    dbscan_min_cluster_count: int = 2
    dbscan_min_clustered_fraction: float = 0.20
    normal_only_split_seed: int = 42
    transformer_validation_fraction: float = 0.10
    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 30
    early_stopping_patience: int = 5
    batch_size_cpu: int = 512
    batch_size_gpu: int = 4096
    position_warning_m: float = 150.0
    position_alert_m: float = 250.0
    speed_error_fraction: float = 0.03
    speed_error_floor_knots: float = 0.3
    course_error_threshold_deg: float = 5.0
    synthetic_seed: int = 42
    tuning: PaperMethodTuningConfig = field(default_factory=lambda: PaperMethodTuningConfig())


@dataclass(frozen=True)
class PaperMethodTuningSearchSpace:
    dbscan_min_samples: list[int] = field(default_factory=lambda: [3, 4, 5])
    dbscan_eps_quantile: list[float] = field(default_factory=lambda: [0.85, 0.90, 0.95])
    dbscan_eps_fallback_quantile: list[float] = field(default_factory=lambda: [0.95, 0.97])
    d_model: list[int] = field(default_factory=lambda: [32, 64, 128])
    nhead: list[int] = field(default_factory=lambda: [2, 4, 8])
    num_encoder_layers: list[int] = field(default_factory=lambda: [1, 2, 3])
    dim_feedforward: list[int] = field(default_factory=lambda: [64, 128, 256])
    dropout: list[float] = field(default_factory=lambda: [0.0, 0.1, 0.2])
    learning_rate: list[float] = field(default_factory=lambda: [3e-4, 1e-3, 3e-3])
    weight_decay: list[float] = field(default_factory=lambda: [0.0, 1e-4, 1e-3])
    early_stopping_patience: list[int] = field(default_factory=lambda: [5, 8])
    batch_size_gpu: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class PaperMethodTuningConfig:
    enabled: bool = False
    output_root: Path = Path("data/processed/paper_method_runs")
    search_strategy: str = "staged_random"
    max_runs: int = 12
    random_seed: int = 42
    selection_metric: str = "utility"
    stage_a_top_k: int = 3
    clustering_degrade_tolerance: float = 0.05
    utility_improvement_margin: float = 0.02
    search_space: PaperMethodTuningSearchSpace = field(default_factory=PaperMethodTuningSearchSpace)


@dataclass(frozen=True)
class VaeMethodConfig:
    output_dir: Path = Path("data/processed/vae_method")
    window_length_minutes: int = 30
    window_stride_minutes: int = 1
    validation_fraction: float = 0.10
    feature_columns: list[str] = field(default_factory=lambda: ["x_m", "y_m", "SOG", "sin_COG", "cos_COG"])
    synthetic_duration_fraction_min: float = 0.40
    synthetic_duration_fraction_max: float = 0.60
    synthetic_window_label_min_fraction: float = 1.0 / 3.0
    latent_dim_candidates: list[int] = field(default_factory=lambda: [8, 16, 32])
    beta_candidates: list[float] = field(default_factory=lambda: [0.001, 0.01, 0.05])
    hidden_dim: int = 256
    batch_size_cpu: int = 512
    batch_size_gpu: int = 4096
    max_epochs: int = 50
    early_stopping_patience: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    random_seed: int = 42
    cluster_min_cluster_size: int = 50
    cluster_min_samples: int = 10
    threshold_quantile: float = 0.99
    beta_warmup_epochs: int = 10
    synthetic_seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    experiment_name: str
    region_name: str
    start_date: date
    end_date: date
    year: int
    download_url_pattern: str
    bbox: BBox
    processing: ProcessingConfig
    paths: PathsConfig
    paper_method: PaperMethodConfig
    vae_method: VaeMethodConfig = field(default_factory=VaeMethodConfig)


def _coerce_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def load_pipeline_config(config_path: Path) -> PipelineConfig:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    start_date = _coerce_date(payload["start_date"])
    end_date = _coerce_date(payload["end_date"])
    processing = payload.get("processing", {})
    paths = payload.get("paths", {})
    paper_method = payload.get("paper_method", {})
    vae_method = payload.get("vae_method", {})
    tuning = paper_method.get("tuning", {})
    tuning_search_space = tuning.get("search_space", {})

    return PipelineConfig(
        experiment_name=payload.get("experiment_name", "noaa_ais_experiment"),
        region_name=payload.get("region_name", "configured_region"),
        start_date=start_date,
        end_date=end_date,
        year=payload.get("year", start_date.year),
        download_url_pattern=payload["download_url_pattern"],
        bbox=BBox(**payload["bbox"]),
        processing=ProcessingConfig(**processing),
        paths=PathsConfig(
            raw_dir=Path(paths.get("raw_dir", "data/raw/noaa_ais")),
            interim_dir=Path(paths.get("interim_dir", "data/interim/ais_bbox")),
            processed_dir=Path(paths.get("processed_dir", "data/processed")),
            figures_dir=Path(paths.get("figures_dir", "reports/figures")),
        ),
        paper_method=PaperMethodConfig(
            output_dir=Path(paper_method.get("output_dir", "data/processed/paper_method")),
            dtw_feature_columns=list(paper_method.get("dtw_feature_columns", ["x_m", "y_m", "SOG", "COG"])),
            dtw_normalization=paper_method.get("dtw_normalization", "minmax_global"),
            dtw_cog_mode=paper_method.get("dtw_cog_mode", "wrapped_degrees"),
            dtw_window=paper_method.get("dtw_window"),
            dtw_workers=paper_method.get("dtw_workers"),
            mdl_cost_advantage=paper_method.get("mdl_cost_advantage", 0.0),
            start_radius_m=paper_method.get("start_radius_m", 3000.0),
            end_radius_m=paper_method.get("end_radius_m", 3000.0),
            grid_cell_size_m=paper_method.get("grid_cell_size_m", 2000.0),
            duration_ratio_max=paper_method.get("duration_ratio_max", 3.0),
            path_length_ratio_max=paper_method.get("path_length_ratio_max", 3.0),
            mean_heading_diff_max_deg=paper_method.get("mean_heading_diff_max_deg", 45.0),
            require_same_type_group=paper_method.get("require_same_type_group", True),
            dbscan_min_samples=paper_method.get("dbscan_min_samples", 4),
            dbscan_eps_quantile=paper_method.get("dbscan_eps_quantile", 0.90),
            dbscan_eps_fallback_quantile=paper_method.get("dbscan_eps_fallback_quantile", 0.95),
            dbscan_min_cluster_count=paper_method.get("dbscan_min_cluster_count", 2),
            dbscan_min_clustered_fraction=paper_method.get("dbscan_min_clustered_fraction", 0.20),
            normal_only_split_seed=paper_method.get("normal_only_split_seed", 42),
            transformer_validation_fraction=paper_method.get("transformer_validation_fraction", 0.10),
            d_model=paper_method.get("d_model", 64),
            nhead=paper_method.get("nhead", 4),
            num_encoder_layers=paper_method.get("num_encoder_layers", 2),
            dim_feedforward=paper_method.get("dim_feedforward", 128),
            dropout=paper_method.get("dropout", 0.1),
            learning_rate=paper_method.get("learning_rate", 1e-3),
            weight_decay=paper_method.get("weight_decay", 1e-4),
            max_epochs=paper_method.get("max_epochs", 30),
            early_stopping_patience=paper_method.get("early_stopping_patience", 5),
            batch_size_cpu=paper_method.get("batch_size_cpu", 512),
            batch_size_gpu=paper_method.get("batch_size_gpu", 4096),
            position_warning_m=paper_method.get("position_warning_m", 150.0),
            position_alert_m=paper_method.get("position_alert_m", 250.0),
            speed_error_fraction=paper_method.get("speed_error_fraction", 0.03),
            speed_error_floor_knots=paper_method.get("speed_error_floor_knots", 0.3),
            course_error_threshold_deg=paper_method.get("course_error_threshold_deg", 5.0),
            synthetic_seed=paper_method.get("synthetic_seed", 42),
            tuning=PaperMethodTuningConfig(
                enabled=tuning.get("enabled", False),
                output_root=Path(tuning.get("output_root", "data/processed/paper_method_runs")),
                search_strategy=tuning.get("search_strategy", "staged_random"),
                max_runs=tuning.get("max_runs", 12),
                random_seed=tuning.get("random_seed", 42),
                selection_metric=tuning.get("selection_metric", "utility"),
                stage_a_top_k=tuning.get("stage_a_top_k", 3),
                clustering_degrade_tolerance=tuning.get("clustering_degrade_tolerance", 0.05),
                utility_improvement_margin=tuning.get("utility_improvement_margin", 0.02),
                search_space=PaperMethodTuningSearchSpace(
                    dbscan_min_samples=list(tuning_search_space.get("dbscan_min_samples", [3, 4, 5])),
                    dbscan_eps_quantile=list(tuning_search_space.get("dbscan_eps_quantile", [0.85, 0.90, 0.95])),
                    dbscan_eps_fallback_quantile=list(
                        tuning_search_space.get("dbscan_eps_fallback_quantile", [0.95, 0.97])
                    ),
                    d_model=list(tuning_search_space.get("d_model", [32, 64, 128])),
                    nhead=list(tuning_search_space.get("nhead", [2, 4, 8])),
                    num_encoder_layers=list(tuning_search_space.get("num_encoder_layers", [1, 2, 3])),
                    dim_feedforward=list(tuning_search_space.get("dim_feedforward", [64, 128, 256])),
                    dropout=list(tuning_search_space.get("dropout", [0.0, 0.1, 0.2])),
                    learning_rate=list(tuning_search_space.get("learning_rate", [3e-4, 1e-3, 3e-3])),
                    weight_decay=list(tuning_search_space.get("weight_decay", [0.0, 1e-4, 1e-3])),
                    early_stopping_patience=list(tuning_search_space.get("early_stopping_patience", [5, 8])),
                    batch_size_gpu=list(tuning_search_space.get("batch_size_gpu", [])),
                ),
            ),
        ),
        vae_method=VaeMethodConfig(
            output_dir=Path(vae_method.get("output_dir", "data/processed/vae_method")),
            window_length_minutes=vae_method.get("window_length_minutes", 30),
            window_stride_minutes=vae_method.get("window_stride_minutes", 1),
            validation_fraction=vae_method.get("validation_fraction", 0.10),
            feature_columns=list(
                vae_method.get("feature_columns", ["x_m", "y_m", "SOG", "sin_COG", "cos_COG"])
            ),
            synthetic_duration_fraction_min=vae_method.get("synthetic_duration_fraction_min", 0.40),
            synthetic_duration_fraction_max=vae_method.get("synthetic_duration_fraction_max", 0.60),
            synthetic_window_label_min_fraction=vae_method.get("synthetic_window_label_min_fraction", 1.0 / 3.0),
            latent_dim_candidates=list(vae_method.get("latent_dim_candidates", [8, 16, 32])),
            beta_candidates=list(vae_method.get("beta_candidates", [0.001, 0.01, 0.05])),
            hidden_dim=vae_method.get("hidden_dim", 256),
            batch_size_cpu=vae_method.get("batch_size_cpu", 512),
            batch_size_gpu=vae_method.get("batch_size_gpu", 4096),
            max_epochs=vae_method.get("max_epochs", 50),
            early_stopping_patience=vae_method.get("early_stopping_patience", 8),
            learning_rate=vae_method.get("learning_rate", 1e-3),
            weight_decay=vae_method.get("weight_decay", 1e-4),
            random_seed=vae_method.get("random_seed", 42),
            cluster_min_cluster_size=vae_method.get("cluster_min_cluster_size", 50),
            cluster_min_samples=vae_method.get("cluster_min_samples", 10),
            threshold_quantile=vae_method.get("threshold_quantile", 0.99),
            beta_warmup_epochs=vae_method.get("beta_warmup_epochs", 10),
            synthetic_seed=vae_method.get("synthetic_seed", 42),
        ),
    )
