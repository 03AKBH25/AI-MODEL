"""Unit tests for inference engine sampling and evaluation metrics."""

from pathlib import Path

import pytest
import torch

from config.model_config import GenerationConfig, ModelConfig, TrainConfig
from data import prepare_splits
from evaluation import compute_perplexity, detect_overfitting, evaluate_model
from inference import InferenceEngine, sample_next_token
from model import DecoderOnlyTransformer
from tokenizer import BPETokenizer
from training import Trainer


def test_sampling_greedy_topk_topp_and_seed() -> None:
    logits = torch.tensor([[0.1, 2.0, 5.0, 1.0, -3.0]])
    # Greedy (temperature=0.0) always picks argmax index 2
    assert int(sample_next_token(logits, temperature=0.0).item()) == 2

    # Top-k=1 also forces index 2 regardless of temperature
    assert int(sample_next_token(logits, temperature=1.2, top_k=1, top_p=None).item()) == 2

    # Top-p=0.5 should only allow tokens in the top nucleus (index 2 dominates softmax)
    g1 = torch.Generator().manual_seed(99)
    g2 = torch.Generator().manual_seed(99)
    s1 = int(sample_next_token(logits, temperature=0.8, top_k=None, top_p=0.5, generator=g1).item())
    s2 = int(sample_next_token(logits, temperature=0.8, top_k=None, top_p=0.5, generator=g2).item())
    assert s1 == s2


def test_perplexity_and_overfitting_detection() -> None:
    assert pytest.approx(compute_perplexity(0.0)) == 1.0
    assert pytest.approx(compute_perplexity(2.0), rel=1e-5) == pytest.approx(7.389056, rel=1e-4)

    healthy = detect_overfitting(
        [{"train_loss": 2.5, "val_loss": 2.6}, {"train_loss": 1.8, "val_loss": 1.9}]
    )
    assert healthy["status"] == "healthy"

    overfit = detect_overfitting(
        [
            {"train_loss": 2.0, "val_loss": 2.1},
            {"train_loss": 1.2, "val_loss": 1.7},
            {"train_loss": 0.8, "val_loss": 2.2},
        ]
    )
    assert overfit["status"] == "overfitting"


def test_end_to_end_checkpoint_inference_and_evaluation(tmp_path: Path) -> None:
    corpus = (
        "Maya walked to the library and read a book about neural networks. "
        "Leo repaired the brass clock in the quiet workshop. "
    ) * 15
    tok = BPETokenizer.train(corpus, vocab_size=290, min_freq=2)
    tok_path = tmp_path / "bpe.json"
    tok.save(tok_path)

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
        max_steps=10,
        warmup_steps=2,
        eval_interval=5,
        eval_batches=2,
        save_interval=10,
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
        tokenizer_type="BPETokenizer",
        tokenizer_path=str(tok_path),
    )
    summary = trainer.train(verbose=False)

    engine = InferenceEngine.from_checkpoint(summary["best_checkpoint"], device="cpu")
    gen_cfg = GenerationConfig(max_new_tokens=20, temperature=0.8, top_k=10, top_p=0.9, seed=7)
    out1 = engine.generate("Maya walked", config=gen_cfg)
    out2 = engine.generate("Maya walked", config=gen_cfg)
    assert out1 == out2
    assert out1.startswith("Maya walked")
    assert len(out1) > len("Maya walked")

    report = evaluate_model(
        engine=engine,
        train_tokens=splits["train"],
        val_tokens=splits["val"],
        prompts=["Maya walked"],
        history=summary["history"],
        batch_size=4,
        num_batches=2,
        gen_config=gen_cfg,
    )
    assert report["train_perplexity"] >= 1.0
    assert report["val_perplexity"] >= 1.0
    assert len(report["samples"]) == 1
