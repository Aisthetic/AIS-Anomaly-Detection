from __future__ import annotations

import argparse
import logging
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from noaa_ais_prep.config import BBox, PipelineConfig, VaeMethodConfig, load_pipeline_config
from noaa_ais_prep.paper_training import _import_torch, select_device, set_torch_seed
from noaa_ais_prep.utils import configure_logging, read_json, write_json
from noaa_ais_prep.vae_common import VAE_FEATURES, get_vae_output_paths, validate_vae_config

LOGGER = logging.getLogger(__name__)


def build_beta_vae_model(config: VaeMethodConfig, latent_dim: int) -> Any:
    torch, nn, _, _ = _import_torch()
    input_dim = int(config.window_length_minutes * len(config.feature_columns))
    hidden_dim = int(config.hidden_dim)
    intermediate_dim = max(hidden_dim // 2, latent_dim * 2)

    class BetaVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.latent_dim = latent_dim
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, intermediate_dim),
                nn.ReLU(),
            )
            self.mu_head = nn.Linear(intermediate_dim, latent_dim)
            self.logvar_head = nn.Linear(intermediate_dim, latent_dim)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, intermediate_dim),
                nn.ReLU(),
                nn.Linear(intermediate_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, input_dim),
            )

        def encode(self, inputs: Any) -> tuple[Any, Any]:
            flat = inputs.reshape(inputs.shape[0], -1)
            hidden = self.encoder(flat)
            return self.mu_head(hidden), self.logvar_head(hidden)

        def reparameterize(self, mu: Any, logvar: Any) -> Any:
            if not self.training:
                return mu
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        def decode(self, z: Any) -> Any:
            restored = self.decoder(z)
            return restored.reshape(-1, config.window_length_minutes, len(config.feature_columns))

        def forward(self, inputs: Any) -> tuple[Any, Any, Any]:
            mu, logvar = self.encode(inputs)
            z = self.reparameterize(mu, logvar)
            return self.decode(z), mu, logvar

    return BetaVAE()


def reconstruction_weights(config: VaeMethodConfig) -> np.ndarray:
    weights = []
    for column in config.feature_columns:
        if column in {"x_m", "y_m"}:
            weights.append(2.0)
        else:
            weights.append(1.0)
    return np.asarray(weights, dtype=np.float32)


def beta_vae_loss(
    reconstructed: Any,
    target: Any,
    mu: Any,
    logvar: Any,
    beta: float,
    weights: Any,
) -> tuple[Any, Any, Any]:
    recon_error = (reconstructed - target) ** 2
    recon_loss = (recon_error * weights.view(1, 1, -1)).mean()
    kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    total = recon_loss + beta * kl_loss
    return total, recon_loss, kl_loss


class WindowDataset:
    def __init__(self, array_path: Path) -> None:
        self.array = np.load(array_path, mmap_mode="r")

    def __len__(self) -> int:
        return int(self.array.shape[0])

    def __getitem__(self, index: int) -> np.ndarray:
        return np.asarray(self.array[index], dtype=np.float32).copy()


def _batch_size_for_device(config: VaeMethodConfig, device: Any) -> int:
    return int(config.batch_size_gpu if device.type == "cuda" else config.batch_size_cpu)


def _train_single_candidate(
    output_dir: Path,
    run_dir: Path,
    config: VaeMethodConfig,
    latent_dim: int,
    target_beta: float,
    device_name: str,
) -> dict[str, Any]:
    torch, nn, DataLoader, Dataset = _import_torch()
    del nn, Dataset
    device = select_device(torch, device_name)
    set_torch_seed(torch, config.random_seed + latent_dim)
    paths = get_vae_output_paths(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_loader = DataLoader(
        WindowDataset(paths["train_windows_path"]),
        batch_size=_batch_size_for_device(config, device),
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        WindowDataset(paths["val_windows_path"]),
        batch_size=_batch_size_for_device(config, device),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_beta_vae_model(config, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    weights = torch.tensor(reconstruction_weights(config), device=device, dtype=torch.float32)

    best_val_loss = float("inf")
    best_epoch = -1
    patience = 0
    history_rows: list[dict[str, float]] = []
    best_model_path = run_dir / "model.pt"

    for epoch in range(1, config.max_epochs + 1):
        beta = float(target_beta * min(epoch / max(config.beta_warmup_epochs, 1), 1.0))
        model.train()
        train_total = 0.0
        train_recon_total = 0.0
        train_kl_total = 0.0
        train_count = 0
        for batch in train_loader:
            batch = batch.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, mu, logvar = model(batch)
            loss, recon_loss, kl_loss = beta_vae_loss(
                reconstructed=reconstructed,
                target=batch,
                mu=mu,
                logvar=logvar,
                beta=beta,
                weights=weights,
            )
            loss.backward()
            optimizer.step()
            batch_count = int(batch.shape[0])
            train_total += float(loss.item()) * batch_count
            train_recon_total += float(recon_loss.item()) * batch_count
            train_kl_total += float(kl_loss.item()) * batch_count
            train_count += batch_count

        model.eval()
        val_total = 0.0
        val_recon_total = 0.0
        val_kl_total = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device=device, dtype=torch.float32)
                reconstructed, mu, logvar = model(batch)
                loss, recon_loss, kl_loss = beta_vae_loss(
                    reconstructed=reconstructed,
                    target=batch,
                    mu=mu,
                    logvar=logvar,
                    beta=target_beta,
                    weights=weights,
                )
                batch_count = int(batch.shape[0])
                val_total += float(loss.item()) * batch_count
                val_recon_total += float(recon_loss.item()) * batch_count
                val_kl_total += float(kl_loss.item()) * batch_count
                val_count += batch_count

        train_loss = train_total / max(train_count, 1)
        val_loss = val_total / max(val_count, 1)
        row = {
            "epoch": float(epoch),
            "beta": beta,
            "train_loss": train_loss,
            "train_reconstruction_loss": train_recon_total / max(train_count, 1),
            "train_kl_loss": train_kl_total / max(train_count, 1),
            "val_loss": val_loss,
            "val_reconstruction_loss": val_recon_total / max(val_count, 1),
            "val_kl_loss": val_kl_total / max(val_count, 1),
        }
        history_rows.append(row)
        LOGGER.info(
            "VAE latent=%s beta=%.4g epoch=%s train_loss=%.6f val_loss=%.6f",
            latent_dim,
            target_beta,
            epoch,
            train_loss,
            val_loss,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": latent_dim,
                    "target_beta": target_beta,
                    "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
                    "feature_columns": config.feature_columns,
                    "architecture": {
                        "model_type": "flattened_beta_vae",
                        "input_shape": [config.window_length_minutes, len(config.feature_columns)],
                        "input_dim": config.window_length_minutes * len(config.feature_columns),
                        "hidden_dim": config.hidden_dim,
                        "latent_dim": latent_dim,
                        "beta": target_beta,
                        "beta_warmup_epochs": config.beta_warmup_epochs,
                        "feature_columns": config.feature_columns,
                    },
                },
                best_model_path,
            )
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                LOGGER.info("VAE early stopping triggered after epoch %s", epoch)
                break

    return {
        "latent_dim": int(latent_dim),
        "beta": float(target_beta),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "epochs_ran": len(history_rows),
        "device": str(device),
        "model_path": str(best_model_path),
        "history": history_rows,
    }


def train_beta_vae(
    processed_dir: Path,
    output_dir: Path,
    bbox: BBox,
    config: VaeMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, Path]:
    validate_vae_config(config)
    paths = get_vae_output_paths(output_dir)
    if paths["best_model_path"].exists() and paths["training_summary_path"].exists() and not overwrite:
        LOGGER.info("Using existing beta-VAE model in %s", output_dir)
        return {"best_model_path": paths["best_model_path"], "training_summary_path": paths["training_summary_path"]}
    if not paths["train_windows_path"].exists() or not paths["val_windows_path"].exists():
        raise FileNotFoundError("VAE training requires window arrays. Run build_vae_windows first.")

    if paths["runs_dir"].exists() and overwrite:
        shutil.rmtree(paths["runs_dir"])
    paths["runs_dir"].mkdir(parents=True, exist_ok=True)

    from noaa_ais_prep.vae_detection import evaluate_validation_candidate

    manifests: list[dict[str, Any]] = []
    best_manifest: dict[str, Any] | None = None
    for latent_dim in config.latent_dim_candidates:
        for beta in config.beta_candidates:
            run_id = f"latent_{latent_dim}_beta_{str(beta).replace('.', 'p')}"
            run_dir = paths["runs_dir"] / run_id
            manifest = _train_single_candidate(
                output_dir=output_dir,
                run_dir=run_dir,
                config=config,
                latent_dim=int(latent_dim),
                target_beta=float(beta),
                device_name=device_name,
            )
            validation_metrics = evaluate_validation_candidate(
                processed_dir=processed_dir,
                output_dir=output_dir,
                bbox=bbox,
                config=config,
                model_path=Path(manifest["model_path"]),
                device_name=device_name,
                overwrite=overwrite,
            )
            manifest["run_id"] = run_id
            manifest["validation_synthetic_metrics"] = validation_metrics
            write_json(run_dir / "run_manifest.json", manifest)
            manifests.append(manifest)
            if best_manifest is None:
                best_manifest = manifest
            else:
                best_key = (
                    best_manifest["validation_synthetic_metrics"].get("auprc", 0.0),
                    -best_manifest["validation_synthetic_metrics"].get("false_positive_rate", 1.0),
                    -best_manifest["best_val_loss"],
                )
                candidate_key = (
                    validation_metrics.get("auprc", 0.0),
                    -validation_metrics.get("false_positive_rate", 1.0),
                    -manifest["best_val_loss"],
                )
                if candidate_key > best_key:
                    best_manifest = manifest

    if best_manifest is None:
        raise RuntimeError("No beta-VAE candidates were trained.")

    shutil.copy2(best_manifest["model_path"], paths["best_model_path"])
    training_summary = {
        "selected_run_id": best_manifest["run_id"],
        "selected_latent_dim": best_manifest["latent_dim"],
        "selected_beta": best_manifest["beta"],
        "best_epoch": best_manifest["best_epoch"],
        "best_val_loss": best_manifest["best_val_loss"],
        "device": best_manifest["device"],
        "candidate_manifests": manifests,
        "feature_columns": config.feature_columns,
        "window_length_minutes": config.window_length_minutes,
    }
    write_json(paths["training_summary_path"], training_summary)
    write_json(paths["run_manifest_path"], best_manifest)
    LOGGER.info("Selected beta-VAE run %s", best_manifest["run_id"])
    return {"best_model_path": paths["best_model_path"], "training_summary_path": paths["training_summary_path"]}


def load_trained_beta_vae(
    output_dir: Path,
    config: VaeMethodConfig,
    device_name: str = "auto",
    model_path: Path | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    torch, _, _, _ = _import_torch()
    device = select_device(torch, device_name)
    checkpoint_path = model_path or get_vae_output_paths(output_dir)["best_model_path"]
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    latent_dim = int(checkpoint["latent_dim"])
    model = build_beta_vae_model(config=config, latent_dim=latent_dim)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, device, checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train beta-VAE models for AIS windows.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="VAE output directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Training device.")
    parser.add_argument("--overwrite", action="store_true", help="Retrain even if model artifacts exist.")
    parser.add_argument("--max-epochs", type=int, help="Override maximum epochs.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, Path, BBox, VaeMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = config.paths.processed_dir if config else Path("data/processed")
    vae_config = config.vae_method if config else VaeMethodConfig()
    overrides: dict[str, Any] = {}
    output_dir = args.output_dir or vae_config.output_dir
    if output_dir != vae_config.output_dir:
        overrides["output_dir"] = output_dir
    if args.max_epochs is not None:
        overrides["max_epochs"] = args.max_epochs
    if overrides:
        vae_config = VaeMethodConfig(**{**vae_config.__dict__, **overrides})
    bbox = config.bbox if config else BBox(min_lon=-74.18, max_lon=-73.88, min_lat=40.48, max_lat=40.72)
    return processed_dir, output_dir, bbox, vae_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    processed_dir, output_dir, bbox, config = _resolve_runtime_config(args)
    train_beta_vae(
        processed_dir=processed_dir,
        output_dir=output_dir,
        bbox=bbox,
        config=config,
        device_name=args.device,
        overwrite=args.overwrite,
    )
    return 0
