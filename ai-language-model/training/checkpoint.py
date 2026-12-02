"""Checkpoint saving and loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from config.model_config import ModelConfig, TrainConfig
from model.transformer import DecoderOnlyTransformer


def save_checkpoint(
    path: str | Path,
    model: DecoderOnlyTransformer,
    optimizer: torch.optim.Optimizer | None,
    model_config: ModelConfig,
    train_config: TrainConfig,
    step: int,
    best_val_loss: float,
    tokenizer_type: str,
    tokenizer_path: str,
    history: list[dict[str, float]] | None = None,
) -> Path:
    """Save model weights, optimizer state, configs, and tokenizer reference to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "tokenizer_type": tokenizer_type,
        "tokenizer_path": tokenizer_path,
        "history": history or [],
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
    weights_only: bool = False,
) -> tuple[DecoderOnlyTransformer, dict[str, Any]]:
    """Restore a `DecoderOnlyTransformer` and metadata dictionary from a checkpoint."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {in_path}")

    target_device = torch.device(device)
    checkpoint = torch.load(in_path, map_location=target_device, weights_only=weights_only)
    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    model = DecoderOnlyTransformer(model_config).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint
