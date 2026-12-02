"""Unit tests for configuration dataclasses."""

import pytest

from config.model_config import GenerationConfig, ModelConfig, TrainConfig


def test_model_config_defaults_and_param_estimate() -> None:
    cfg = ModelConfig()
    assert cfg.head_dim == cfg.d_model // cfg.n_head
    est = cfg.estimate_parameters()
    assert 500_000 < est < 2_000_000


def test_model_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible by n_head"):
        ModelConfig(d_model=130, n_head=4)

    with pytest.raises(ValueError, match="vocab_size"):
        ModelConfig(vocab_size=0)


def test_config_serialization_roundtrip() -> None:
    m_cfg = ModelConfig(vocab_size=320, block_size=64, n_layer=2, n_head=4, d_model=64, d_ff=256)
    assert ModelConfig.from_dict(m_cfg.to_dict()) == m_cfg

    t_cfg = TrainConfig(batch_size=8, max_steps=100)
    assert TrainConfig.from_dict(t_cfg.to_dict()) == t_cfg


def test_generation_config_validation() -> None:
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=1.5)
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=-0.1)
