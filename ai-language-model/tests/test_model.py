"""Unit tests for the decoder-only Transformer architecture."""

import pytest
import torch

from config.model_config import ModelConfig
from model import CausalSelfAttention, DecoderOnlyTransformer


def test_transformer_shapes_and_parameter_count() -> None:
    cfg = ModelConfig(
        vocab_size=300,
        block_size=32,
        n_layer=2,
        n_head=4,
        d_model=64,
        d_ff=256,
        dropout=0.0,
        tie_weights=True,
    )
    model = DecoderOnlyTransformer(cfg)
    assert model.lm_head.weight is model.token_emb.weight
    assert model.count_parameters() == cfg.estimate_parameters()

    idx = torch.randint(0, cfg.vocab_size, (3, 16))
    targets = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(idx, targets)

    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)


def test_causal_masking_prevents_future_leakage() -> None:
    cfg = ModelConfig(
        vocab_size=128,
        block_size=16,
        n_layer=2,
        n_head=4,
        d_model=64,
        d_ff=256,
        dropout=0.0,
    )
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    x2 = torch.tensor([[1, 2, 3, 4, 99, 100, 101, 102]])

    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    # First 4 positions must be identical since future tokens at indices 4..7 are masked
    assert torch.allclose(logits1[:, :4, :], logits2[:, :4, :], atol=1e-6)
    # Position 4+ must differ because token at index 4 changed
    assert not torch.allclose(logits1[:, 4:, :], logits2[:, 4:, :], atol=1e-4)


def test_attention_weights_are_lower_triangular() -> None:
    cfg = ModelConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, d_model=32, d_ff=128, dropout=0.0)
    attn = CausalSelfAttention(cfg)
    attn.eval()
    x = torch.randn(2, 8, 32)
    _, weights = attn(x, return_weights=True)
    assert weights.shape == (2, 2, 8, 8)
    upper = torch.triu(weights, diagonal=1)
    assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-7)


def test_backward_pass_gradients_and_seq_limit() -> None:
    cfg = ModelConfig(vocab_size=64, block_size=8, n_layer=2, n_head=2, d_model=32, d_ff=128)
    model = DecoderOnlyTransformer(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 8))
    targets = torch.randint(0, cfg.vocab_size, (2, 8))

    _, loss = model(idx, targets)
    assert loss is not None
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"

    with pytest.raises(ValueError, match="exceeds model block_size"):
        model(torch.randint(0, cfg.vocab_size, (1, 9)))
