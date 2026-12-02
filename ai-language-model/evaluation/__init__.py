"""Evaluation metrics and overfitting diagnostics."""

from evaluation.metrics import (
    compute_perplexity,
    detect_overfitting,
    evaluate_model,
    evaluate_split,
)

__all__ = [
    "compute_perplexity",
    "detect_overfitting",
    "evaluate_model",
    "evaluate_split",
]
