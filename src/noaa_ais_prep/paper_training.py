from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from noaa_ais_prep.config import PaperMethodConfig, PipelineConfig, load_pipeline_config
from noaa_ais_prep.paper_common import PAPER_SEQUENCE_FEATURES, build_sequence_samples, get_paper_output_paths
from noaa_ais_prep.utils import configure_logging, read_json, write_json

LOGGER = logging.getLogger(__name__)


def _import_torch() -> Any:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for the paper Transformer stage. Install project dependencies with torch available."
        ) from exc
    return torch, nn, DataLoader, Dataset


def select_device(torch: Any, device: str) -> Any:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if device == "mps":
        if not (getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()):
            raise ValueError("MPS was requested but is not available.")
        return torch.device("mps")
    if device == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_torch_seed(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz_bundle(path: Path) -> dict[str, np.ndarray]:
    bundle = np.load(path)
    return {key: bundle[key] for key in bundle.files}


def load_val_samples(output_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]], int]:
    paths = get_paper_output_paths(output_dir)
    stats_payload = read_json(paths["normalization_stats_path"])
    stats = stats_payload["stats"]
    sequence_length = int(stats_payload["sequence_length"])
    val_df = pd.read_parquet(paths["normal_val_path"])
    val_samples = build_sequence_samples(
        frame=val_df,
        stats=stats,
        sequence_length=sequence_length,
        feature_columns=PAPER_SEQUENCE_FEATURES,
    )
    return val_samples, stats, sequence_length


def build_model(config: PaperMethodConfig) -> Any:
    torch, nn, _, _ = _import_torch()

    class PositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512) -> None:
            super().__init__()
            position = torch.arange(max_len).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10_000.0) / d_model))
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: Any) -> Any:
            return x + self.pe[:, : x.size(1)]

    class PaperTransformerRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # The paper specifies position coding, multihead self-attention,
            # residual connections, normalization, and a fully connected output head.
            # PyTorch's TransformerEncoderLayer provides the attention, residual,
            # and normalization blocks internally.
            self.input_projection = nn.Linear(len(PAPER_SEQUENCE_FEATURES), config.d_model)
            self.positional_encoding = PositionalEncoding(config.d_model, max_len=64)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation="relu",
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_encoder_layers)
            self.dropout = nn.Dropout(config.dropout)
            self.head = nn.Linear(config.d_model, len(PAPER_SEQUENCE_FEATURES))

        def forward(self, inputs: Any) -> Any:
            x = self.input_projection(inputs)
            x = self.positional_encoding(x)
            x = self.encoder(x)
            x = self.dropout(x[:, -1, :])
            return self.head(x)

    return PaperTransformerRegressor()


def train_model(
    output_dir: Path,
    config: PaperMethodConfig,
    device_name: str = "auto",
    overwrite: bool = False,
) -> dict[str, Path]:
    paths = get_paper_output_paths(output_dir)
    if paths["best_model_path"].exists() and paths["training_history_path"].exists() and not overwrite:
        LOGGER.info("Using existing trained paper Transformer artifacts in %s", output_dir)
        return {
            "best_model_path": paths["best_model_path"],
            "training_history_path": paths["training_history_path"],
        }

    torch, nn, DataLoader, Dataset = _import_torch()
    device = select_device(torch, device_name)
    set_torch_seed(torch, config.normal_only_split_seed)

    train_bundle = load_npz_bundle(paths["train_npz_path"])
    val_bundle, _, _ = load_val_samples(output_dir=output_dir)

    class SequenceDataset(Dataset):
        def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
            self.x = x
            self.y = y

        def __len__(self) -> int:
            return int(self.x.shape[0])

        def __getitem__(self, index: int) -> tuple[Any, Any]:
            return torch.from_numpy(self.x[index]), torch.from_numpy(self.y[index])

    batch_size = config.batch_size_gpu if device.type == "cuda" else config.batch_size_cpu
    train_loader = DataLoader(
        SequenceDataset(train_bundle["X"], train_bundle["y"]),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        SequenceDataset(val_bundle["X"], val_bundle["y"]),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = build_model(config)
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_val_loss = float("inf")
    best_epoch = -1
    patience = 0
    history_rows: list[dict[str, Any]] = []
    architecture = {
        "model_type": "encoder_only_transformer_regressor",
        "input_feature_columns": PAPER_SEQUENCE_FEATURES,
        "sequence_length": 10,
        "input_projection": [len(PAPER_SEQUENCE_FEATURES), config.d_model],
        "positional_encoding": "sinusoidal",
        "attention_type": "multihead_self_attention",
        "num_attention_heads": config.nhead,
        "num_encoder_layers": config.num_encoder_layers,
        "feedforward_dim": config.dim_feedforward,
        "dropout": config.dropout,
        "encoder_residual_connections": True,
        "encoder_layer_normalization": True,
        "decoder_replaced_with_fully_connected_head": True,
    }

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_samples = 0
        for features, target in train_loader:
            features = features.to(device=device, dtype=torch.float32)
            target = target.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(features)
            loss = criterion(prediction, target)
            loss.backward()
            optimizer.step()
            batch_size_actual = int(features.shape[0])
            train_loss_total += float(loss.item()) * batch_size_actual
            train_samples += batch_size_actual

        model.eval()
        val_loss_total = 0.0
        val_samples = 0
        with torch.no_grad():
            for features, target in val_loader:
                features = features.to(device=device, dtype=torch.float32)
                target = target.to(device=device, dtype=torch.float32)
                prediction = model(features)
                loss = criterion(prediction, target)
                batch_size_actual = int(features.shape[0])
                val_loss_total += float(loss.item()) * batch_size_actual
                val_samples += batch_size_actual

        train_loss = train_loss_total / max(train_samples, 1)
        val_loss = val_loss_total / max(val_samples, 1)
        history_rows.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        LOGGER.info("Epoch %s train_loss=%.6f val_loss=%.6f", epoch, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        key: (str(value) if isinstance(value, Path) else value)
                        for key, value in config.__dict__.items()
                    },
                    "feature_columns": PAPER_SEQUENCE_FEATURES,
                    "architecture": architecture,
                },
                paths["best_model_path"],
            )
        else:
            patience += 1
            if patience >= config.early_stopping_patience:
                LOGGER.info("Early stopping triggered after epoch %s", epoch)
                break

    history = {
        "device": str(device),
        "epochs_ran": len(history_rows),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "train_samples": int(train_bundle["X"].shape[0]),
        "val_samples": int(val_bundle["X"].shape[0]),
        "architecture": architecture,
        "history": history_rows,
    }
    write_json(paths["training_history_path"], history)
    return {
        "best_model_path": paths["best_model_path"],
        "training_history_path": paths["training_history_path"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the Liu-style paper Transformer on normal-only sequences.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--output-dir", type=Path, help="Paper-method output directory.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="Training device.")
    parser.add_argument("--overwrite", action="store_true", help="Retrain even if model artifacts already exist.")
    parser.add_argument("--max-epochs", type=int, help="Override the maximum epoch count.")
    parser.add_argument("--batch-size-cpu", type=int, help="Override CPU batch size.")
    parser.add_argument("--batch-size-gpu", type=int, help="Override GPU batch size.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def _resolve_runtime_config(args: argparse.Namespace) -> tuple[Path, PaperMethodConfig]:
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    output_dir = args.output_dir or (config.paper_method.output_dir if config else Path("data/processed/paper_method"))
    paper_config = config.paper_method if config else PaperMethodConfig(output_dir=output_dir)
    overrides = {
        "output_dir": output_dir,
        "max_epochs": args.max_epochs if args.max_epochs is not None else paper_config.max_epochs,
        "batch_size_cpu": args.batch_size_cpu if args.batch_size_cpu is not None else paper_config.batch_size_cpu,
        "batch_size_gpu": args.batch_size_gpu if args.batch_size_gpu is not None else paper_config.batch_size_gpu,
    }
    paper_config = PaperMethodConfig(**{**paper_config.__dict__, **overrides})
    return output_dir, paper_config


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    output_dir, config = _resolve_runtime_config(args)
    train_model(output_dir=output_dir, config=config, device_name=args.device, overwrite=args.overwrite)
    return 0
