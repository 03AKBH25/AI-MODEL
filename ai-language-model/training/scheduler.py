"""Learning rate scheduler: linear warmup followed by cosine decay."""

from __future__ import annotations

import math


def get_cosine_warmup_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Compute learning rate for `step` using linear warmup + cosine annealing."""
    if step < 0:
        raise ValueError(f"step must be non-negative, got {step}")

    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)

    if step >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine_factor
