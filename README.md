# NOAA MarineCadastre AIS Dataset Preparation

This project builds a clean, reproducible preprocessing pipeline for NOAA MarineCadastre AIS Broadcast Points, aligned with the dataset preparation needs of trajectory clustering and anomaly detection workflows.

The default experiment reproduces a New York / New Jersey Harbor subset for June 2022 using chunked processing so the nationwide raw NOAA daily CSVs do not need to be loaded into memory at once.

## Project layout

```text
configs/
  ny_harbor_2022_06.yaml
src/
  download_noaa_ais.py
  filter_bbox.py
  preprocess_trajectories.py
  build_sequences.py
  prepare_paper_method.py
  compute_paper_dtw.py
  cluster_paper_trajectories.py
  build_paper_sequences.py
  train_paper_transformer.py
  detect_paper_anomalies.py
  run_paper_method.py
  quality_report.py
  run_pipeline.py
scripts/
  plot_sample_map.py
tests/
```

## Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

## Default configuration

The default config is in [configs/ny_harbor_2022_06.yaml](/Users/zak/Desktop/Code/GenAIS/configs/ny_harbor_2022_06.yaml).

It uses:

- Region: New York / New Jersey Harbor
- Bounding box: `[-74.18, -73.88, 40.48, 40.72]`
- Period: `2022-06-01` through `2022-06-30`
- Raw downloads: `data/raw/noaa_ais/`
- Filtered Parquet partitions: `data/interim/ais_bbox/`
- Processed outputs: `data/processed/`

## Run each step

Download NOAA daily ZIP files:

```bash
python src/download_noaa_ais.py --config configs/ny_harbor_2022_06.yaml
```

Filter nationwide raw AIS files to the bounding box in chunks:

```bash
python src/filter_bbox.py --config configs/ny_harbor_2022_06.yaml
```

Build cleaned trajectories and deterministic train/test MMSI split:

```bash
python src/preprocess_trajectories.py --config configs/ny_harbor_2022_06.yaml
```

Build Transformer-ready sequence datasets:

```bash
python src/build_sequences.py --config configs/ny_harbor_2022_06.yaml
```

Generate the markdown quality report:

```bash
python src/quality_report.py --config configs/ny_harbor_2022_06.yaml
```

Prepare phase-1 artifacts for the Liu et al. method:

```bash
python src/prepare_paper_method.py --config configs/ny_harbor_2022_06.yaml
```

Compute sparse DTW distances over the MDL-compressed candidate pairs:

```bash
python src/compute_paper_dtw.py --config configs/ny_harbor_2022_06.yaml
```

Cluster trajectories with sparse DBSCAN over the DTW graph:

```bash
python src/cluster_paper_trajectories.py --config configs/ny_harbor_2022_06.yaml
```

Build normal-only paper train/val/test splits and sequence artifacts:

```bash
python src/build_paper_sequences.py --config configs/ny_harbor_2022_06.yaml
```

Train the paper Transformer:

```bash
python src/train_paper_transformer.py --config configs/ny_harbor_2022_06.yaml --device auto
```

Score real and synthetic anomalies:

```bash
python src/detect_paper_anomalies.py --config configs/ny_harbor_2022_06.yaml --device auto
```

Run the full paper pipeline in one command:

```bash
python src/run_paper_method.py --config configs/ny_harbor_2022_06.yaml --stage all --device auto
```

Run the paper-faithful tuning workflow with validation-calibrated thresholds:

```bash
python src/tune_paper_method.py --config configs/ny_harbor_2022_06.yaml --device auto --overwrite
```

Build beta-VAE windows:

```bash
python src/build_vae_windows.py --config configs/ny_harbor_2022_06.yaml
```

Train the beta-VAE search:

```bash
python src/train_beta_vae.py --config configs/ny_harbor_2022_06.yaml --device auto
```

Cluster trajectories in beta-VAE latent space:

```bash
python src/cluster_vae_latent.py --config configs/ny_harbor_2022_06.yaml --device auto
```

Score beta-VAE real and synthetic anomalies:

```bash
python src/detect_vae_anomalies.py --config configs/ny_harbor_2022_06.yaml --device auto
```

Run the full beta-VAE method in one command:

```bash
python src/run_vae_method.py --config configs/ny_harbor_2022_06.yaml --stage all --device auto
```

Plot validation figures:

```bash
python scripts/plot_sample_map.py --config configs/ny_harbor_2022_06.yaml
```

Run the full pipeline in one command:

```bash
python src/run_pipeline.py --config configs/ny_harbor_2022_06.yaml --make-plots
```

## Outputs

Key outputs created by the pipeline:

- `data/raw/noaa_ais/download_manifest.csv`
- `data/interim/ais_bbox/date=YYYY-MM-DD/*.parquet`
- `data/interim/ais_bbox_manifest.csv`
- `data/processed/trajectories_clean.parquet`
- `data/processed/train_trajectories.parquet`
- `data/processed/test_trajectories.parquet`
- `data/processed/split_mmsi.csv`
- `data/processed/normalization_stats.json`
- `data/processed/transformer_train.npz`
- `data/processed/transformer_test.npz`
- `data/processed/preprocess_summary.json`
- `data/processed/quality_report.md`
- `data/processed/paper_method/trajectories_mdl.parquet`
- `data/processed/paper_method/trajectory_summaries.parquet`
- `data/processed/paper_method/dtw_candidate_pairs.parquet`
- `data/processed/paper_method/paper_method_stage1_summary.{json,md}`
- `data/processed/paper_method/dtw_distances.parquet`
- `data/processed/paper_method/dtw_distance_stats.json`
- `data/processed/paper_method/trajectory_clusters.parquet`
- `data/processed/paper_method/cluster_summary.json`
- `data/processed/paper_method/normal_trajectories.parquet`
- `data/processed/paper_method/normal_train_trajectories.parquet`
- `data/processed/paper_method/normal_val_trajectories.parquet`
- `data/processed/paper_method/normal_test_trajectories.parquet`
- `data/processed/paper_method/normal_split_mmsi.csv`
- `data/processed/paper_method/normalization_stats.json`
- `data/processed/paper_method/transformer_train.npz`
- `data/processed/paper_method/transformer_test.npz`
- `data/processed/paper_method/best_model.pt`
- `data/processed/paper_method/training_history.json`
- `data/processed/paper_method/synthetic_anomalies.parquet`
- `data/processed/paper_method/synthetic_detection_results.parquet`
- `data/processed/paper_method/synthetic_evaluation.json`
- `data/processed/paper_method/real_anomaly_scores.parquet`
- `data/processed/paper_method/manual_review_candidates.parquet`
- `data/processed/paper_method/paper_method_report.md`
- `data/processed/paper_method/calibrated_thresholds.json`
- `data/processed/paper_method_runs/baseline_snapshot/*`
- `data/processed/paper_method_runs/leaderboard.csv`
- `data/processed/paper_method_runs/leaderboard.json`
- `data/processed/paper_method_runs/tuning_comparison_report.md`
- `data/processed/paper_method_runs/runs/*/run_manifest.json`
- `data/processed/paper_method_runs/runs/*/tuning_run_report.md`
- `data/processed/vae_method/windows/*.npy`
- `data/processed/vae_method/windows/*.parquet`
- `data/processed/vae_method/best_beta_vae.pt`
- `data/processed/vae_method/training_summary.json`
- `data/processed/vae_method/trajectory_latent_embeddings.parquet`
- `data/processed/vae_method/trajectory_clusters.parquet`
- `data/processed/vae_method/cluster_summary.json`
- `data/processed/vae_method/synthetic_test_evaluation.json`
- `data/processed/vae_method/real_window_scores.parquet`
- `data/processed/vae_method/vae_method_report.md`
- `reports/figures/vae_method/*.png`
- `reports/figures/paper_method/*.png`
- `reports/figures/*.png`

## Notes on memory usage

- Raw NOAA daily AIS files are processed from ZIP files in streaming chunks.
- Only the spatially filtered harbor subset is loaded into memory for later trajectory construction.
- The chunk size is configurable in the YAML config and in the CLI.

## Run tests

```bash
pytest
```
