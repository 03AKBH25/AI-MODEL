"""Memory-efficient training pipeline for the decoder-only Transformer."""

from __future__ import annotations

import contextlib
import csv
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config.model_config import ModelConfig, TrainConfig
from data.dataset import get_random_batch
from model.transformer import DecoderOnlyTransformer
from training.checkpoint import save_checkpoint
from training.scheduler import get_cosine_warmup_lr


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, otherwise CPU, with clear validation."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was explicitly requested, but `torch.cuda.is_available()` is False. "
            "Use device='auto' or device='cpu' for CPU fallback."
        )
    return torch.device(requested)


class Trainer:
    """Handles AdamW optimization, AMP (CUDA only), gradient accumulation, and logging."""

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        model_config: ModelConfig,
        train_config: TrainConfig,
        train_tokens: torch.Tensor,
        val_tokens: torch.Tensor,
        tokenizer_type: str,
        tokenizer_path: str,
    ) -> None:
        self.device = resolve_device(train_config.device)
        self.model = model.to(self.device)
        self.model_config = model_config
        self.train_config = train_config
        self.train_tokens = train_tokens
        self.val_tokens = val_tokens
        self.tokenizer_type = tokenizer_type
        self.tokenizer_path = tokenizer_path

        # Mixed precision is only enabled on CUDA where float16 autocast helps VRAM/throughput
        self.amp_enabled = bool(train_config.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        param_groups = self.model.get_optimizer_param_groups(train_config.weight_decay)
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=train_config.learning_rate,
            betas=train_config.betas,
        )

        self.rng = torch.Generator().manual_seed(train_config.seed)
        self.history: list[dict[str, float]] = []

    def _autocast_context(self) -> Any:
        if self.amp_enabled:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def estimate_losses(self, eval_batches: int | None = None) -> dict[str, float]:
        """Evaluate average cross-entropy loss on train and validation splits."""
        self.model.eval()
        n_batches = eval_batches or self.train_config.eval_batches
        results: dict[str, float] = {}

        for split_name, tokens in (("train", self.train_tokens), ("val", self.val_tokens)):
            losses: list[float] = []
            for _ in range(n_batches):
                x, y = get_random_batch(
                    tokens,
                    block_size=self.model_config.block_size,
                    batch_size=self.train_config.batch_size,
                    device=self.device,
                    generator=self.rng,
                )
                with self._autocast_context():
                    _, loss = self.model(x, y)
                if loss is not None:
                    losses.append(float(loss.item()))
            results[split_name] = sum(losses) / max(1, len(losses))

        self.model.train()
        return results

    def train(self, verbose: bool = True) -> dict[str, Any]:
        """Run the full training loop with warmup+cosine LR schedule and checkpointing."""
        torch.manual_seed(self.train_config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.train_config.seed)

        ckpt_dir = Path(self.train_config.checkpoint_dir)
        log_dir = Path(self.train_config.log_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        best_ckpt_path = ckpt_dir / "best_model.pt"
        last_ckpt_path = ckpt_dir / "last_model.pt"
        start_time = time.perf_counter()

        self.model.train()
        grad_accum = self.train_config.gradient_accumulation_steps

        for step in range(1, self.train_config.max_steps + 1):
            lr = get_cosine_warmup_lr(
                step=step - 1,
                max_steps=self.train_config.max_steps,
                warmup_steps=self.train_config.warmup_steps,
                max_lr=self.train_config.learning_rate,
                min_lr=self.train_config.min_lr,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(grad_accum):
                x, y = get_random_batch(
                    self.train_tokens,
                    block_size=self.model_config.block_size,
                    batch_size=self.train_config.batch_size,
                    device=self.device,
                    generator=self.rng,
                )
                with self._autocast_context():
                    _, loss = self.model(x, y)
                if loss is None:
                    raise RuntimeError("Model returned None loss when targets were provided.")
                scaled_loss = loss / grad_accum
                self.scaler.scale(scaled_loss).backward()
                accum_loss += float(loss.item()) / grad_accum

            if self.train_config.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.train_config.grad_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()

            should_eval = (
                step == 1
                or step % self.train_config.eval_interval == 0
                or step == self.train_config.max_steps
            )
            if should_eval:
                metrics = self.estimate_losses()
                train_loss = metrics["train"]
                val_loss = metrics["val"]
                val_ppl = math.exp(min(val_loss, 20.0))
                elapsed = time.perf_counter() - start_time

                record = {
                    "step": float(step),
                    "lr": lr,
                    "step_loss": accum_loss,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_perplexity": val_ppl,
                    "elapsed_sec": elapsed,
                }
                self.history.append(record)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        best_ckpt_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        model_config=self.model_config,
                        train_config=self.train_config,
                        step=step,
                        best_val_loss=best_val_loss,
                        tokenizer_type=self.tokenizer_type,
                        tokenizer_path=self.tokenizer_path,
                        history=self.history,
                    )

                if verbose:
                    print(
                        f"step {step:4d}/{self.train_config.max_steps} | "
                        f"lr {lr:.2e} | train_loss {train_loss:.4f} | "
                        f"val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f} | "
                        f"{elapsed:.1f}s"
                    )

            if step % self.train_config.save_interval == 0 or step == self.train_config.max_steps:
                save_checkpoint(
                    last_ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    model_config=self.model_config,
                    train_config=self.train_config,
                    step=step,
                    best_val_loss=best_val_loss,
                    tokenizer_type=self.tokenizer_type,
                    tokenizer_path=self.tokenizer_path,
                    history=self.history,
                )

        metrics_csv = self.save_metrics_csv(log_dir / "training_metrics.csv")
        loss_plot = self.plot_losses(log_dir / "loss_curve.png")

        return {
            "device": str(self.device),
            "amp_enabled": self.amp_enabled,
            "best_val_loss": best_val_loss,
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(last_ckpt_path),
            "metrics_csv": str(metrics_csv),
            "loss_plot": str(loss_plot),
            "history": self.history,
        }

    def save_metrics_csv(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.history:
            return out_path
        fieldnames = list(self.history[0].keys())
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)
        return out_path

    def plot_losses(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.history:
            return out_path

        steps = [row["step"] for row in self.history]
        train_losses = [row["train_loss"] for row in self.history]
        val_losses = [row["val_loss"] for row in self.history]

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(steps, train_losses, label="Train Loss", marker="o", markersize=3)
        ax.plot(steps, val_losses, label="Validation Loss", marker="s", markersize=3)
        ax.set_title("Language Model Training & Validation Loss")
        ax.set_xlabel("Optimization Step")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return out_path
