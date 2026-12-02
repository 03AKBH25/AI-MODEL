"""Model evaluation: loss, perplexity, overfitting diagnostics, and sample generation."""

from __future__ import annotations

import math
from typing import Any

import torch

from config.model_config import GenerationConfig
from data.dataset import get_random_batch
from inference.generator import InferenceEngine
from model.transformer import DecoderOnlyTransformer


def compute_perplexity(loss: float) -> float:
    """Convert cross-entropy loss (nats) into perplexity `exp(loss)`."""
    if loss < 0.0:
        raise ValueError(f"Cross-entropy loss cannot be negative, got {loss}")
    return math.exp(min(loss, 50.0))


@torch.inference_mode()
def evaluate_split(
    model: DecoderOnlyTransformer,
    token_ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    num_batches: int = 20,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> float:
    """Estimate average cross-entropy loss across random batches of a split."""
    model.eval()
    target_device = torch.device(device)
    rng = torch.Generator().manual_seed(seed)
    losses: list[float] = []

    for _ in range(num_batches):
        x, y = get_random_batch(
            token_ids,
            block_size=block_size,
            batch_size=batch_size,
            device=target_device,
            generator=rng,
        )
        _, loss = model(x, y)
        if loss is not None:
            losses.append(float(loss.item()))

    return sum(losses) / max(1, len(losses))


def detect_overfitting(
    history: list[dict[str, float]],
    gap_threshold: float = 0.35,
    rebound_threshold: float = 0.10,
) -> dict[str, Any]:
    """Inspect train vs. validation loss history for memorization / overfitting."""
    if not history:
        return {"status": "unknown", "reason": "No evaluation history available."}

    final = history[-1]
    train_loss = float(final["train_loss"])
    val_loss = float(final["val_loss"])
    best_val = min(float(row["val_loss"]) for row in history)

    gap = val_loss - train_loss
    rebound = val_loss - best_val

    if rebound > rebound_threshold and gap > gap_threshold:
        status = "overfitting"
        advice = (
            "Validation loss rose after reaching a minimum while train loss stayed lower. "
            "Increase dropout, add more training data, or stop at the best checkpoint."
        )
    elif gap > gap_threshold or rebound > rebound_threshold:
        status = "mild_overfitting"
        advice = (
            "Moderate gap or slight validation rebound observed. "
            "Prefer `best_model.pt` over `last_model.pt`."
        )
    else:
        status = "healthy"
        advice = "Validation loss tracks training loss closely without notable overfitting."

    return {
        "status": status,
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "best_val_loss": best_val,
        "generalization_gap": gap,
        "val_rebound": rebound,
        "advice": advice,
    }


def evaluate_model(
    engine: InferenceEngine,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    prompts: list[str],
    history: list[dict[str, float]] | None = None,
    batch_size: int = 16,
    num_batches: int = 20,
    gen_config: GenerationConfig | None = None,
) -> dict[str, Any]:
    """Run full quantitative + qualitative evaluation on a loaded InferenceEngine."""
    block_size = engine.model.config.block_size
    train_loss = evaluate_split(
        engine.model,
        train_tokens,
        block_size=block_size,
        batch_size=batch_size,
        num_batches=num_batches,
        device=engine.device,
    )
    val_loss = evaluate_split(
        engine.model,
        val_tokens,
        block_size=block_size,
        batch_size=batch_size,
        num_batches=num_batches,
        device=engine.device,
    )

    samples = [
        {"prompt": p, "output": engine.generate(p, config=gen_config)}
        for p in prompts
    ]

    return {
        "train_loss": train_loss,
        "val_loss": val_loss,
        "train_perplexity": compute_perplexity(train_loss),
        "val_perplexity": compute_perplexity(val_loss),
        "overfitting": detect_overfitting(history or []),
        "samples": samples,
    }
