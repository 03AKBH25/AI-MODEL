"""Unit tests for LR scheduler, checkpointing, and training pipeline."""

from pathlib import Path

import pytest
import torch

from config.model_config import ModelConfig, TrainConfig
from data import prepare_splits
from model import DecoderOnlyTransformer
from tokenizer import CharTokenizer
from training import Trainer, get_cosine_warmup_lr, load_checkpoint, resolve_device


def test_cosine_warmup_scheduler() -> None:
    lr_start = get_cosine_warmup_lr(step=0, max_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_peak = get_cosine_warmup_lr(step=9, max_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_end = get_cosine_warmup_lr(step=100, max_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)

    assert pytest.approx(lr_start) == 1e-4
    assert pytest.approx(lr_peak) == 1e-3
    assert pytest.approx(lr_end) == 1e-4


def test_resolve_device_cpu_fallback() -> None:
    dev = resolve_device("auto")
    assert dev.type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA was explicitly requested"):
            resolve_device("cuda")


def test_tiny_training_reduces_loss_and_checkpoints_reload(tmp_path: Path) -> None:
    corpus = ("the quick brown fox jumps over the lazy dog. " * 20).strip()
    tok = CharTokenizer.train(corpus)
    splits = prepare_splits(corpus, tok, train_ratio=0.85)

    m_cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        block_size=16,
        n_layer=1,
        n_head=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
    )
    t_cfg = TrainConfig(
        batch_size=4,
        gradient_accumulation_steps=1,
        max_steps=20,
        learning_rate=3e-3,
        min_lr=3e-4,
        warmup_steps=4,
        eval_interval=10,
        eval_batches=3,
        save_interval=20,
        device="cpu",
        checkpoint_dir=str(tmp_path / "ckpts"),
        log_dir=str(tmp_path / "logs"),
    )

    model = DecoderOnlyTransformer(m_cfg)
    trainer = Trainer(
        model=model,
        model_config=m_cfg,
        train_config=t_cfg,
        train_tokens=splits["train"],
        val_tokens=splits["val"],
        tokenizer_type="CharTokenizer",
        tokenizer_path=str(tmp_path / "tok.json"),
    )
    summary = trainer.train(verbose=False)

    history = summary["history"]
    assert len(history) >= 2
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert Path(summary["best_checkpoint"]).exists()
    assert Path(summary["metrics_csv"]).exists()
    assert Path(summary["loss_plot"]).exists()

    reloaded_model, meta = load_checkpoint(summary["last_checkpoint"], device="cpu")
    reloaded_model.eval()
    model.eval()
    sample_x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.no_grad():
        logits_orig, _ = model(sample_x)
        logits_loaded, _ = reloaded_model(sample_x)
    assert torch.allclose(logits_orig, logits_loaded, atol=1e-6)
    assert meta["step"] == 20
