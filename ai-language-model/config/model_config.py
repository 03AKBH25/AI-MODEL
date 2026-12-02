"""Model, training, and inference configuration dataclasses.

Designed for a 4GB VRAM GPU (e.g., NVIDIA GTX 1650) with safe CPU fallback.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Architecture hyperparameters for the decoder-only Transformer.

    Default ("tiny") configuration (~0.85M parameters with vocab_size=512):
    - block_size=128: maximum context window length in tokens
    - d_model=128: token embedding & residual stream width
    - n_head=4: number of attention heads (head_dim = 128 // 4 = 32)
    - n_layer=4: number of stacked Transformer decoder blocks
    - d_ff=512: feed-forward hidden dimension (4 * d_model)
    """

    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    d_ff: int = 512
    dropout: float = 0.1
    bias: bool = True
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer must be positive, got {self.n_layer}")
        if self.n_head <= 0:
            raise ValueError(f"n_head must be positive, got {self.n_head}")
        if self.d_model <= 0 or self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive and divisible by n_head ({self.n_head})"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        """Dimension per attention head."""
        return self.d_model // self.n_head

    def estimate_parameters(self) -> int:
        """Estimate total trainable parameters for memory planning."""
        # Embeddings: token + learned positional
        emb = self.vocab_size * self.d_model + self.block_size * self.d_model
        # Per block: QKV proj (3*d^2) + out proj (d^2) + FFN (2*d*d_ff) + 2 LayerNorms (4*d)
        attn_params = 4 * self.d_model * self.d_model + (4 * self.d_model if self.bias else 0)
        ffn_params = 2 * self.d_model * self.d_ff + (self.d_ff + self.d_model if self.bias else 0)
        ln_params = 4 * self.d_model
        blocks = self.n_layer * (attn_params + ffn_params + ln_params)
        final_ln = 2 * self.d_model
        lm_head = 0 if self.tie_weights else self.vocab_size * self.d_model
        return emb + blocks + final_ln + lm_head

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        return cls(**data)


@dataclass
class TrainConfig:
    """Training hyperparameters tuned for 4GB VRAM and 16GB system RAM."""

    batch_size: int = 16
    gradient_accumulation_steps: int = 2
    max_steps: int = 600
    learning_rate: float = 5e-4
    min_lr: float = 5e-5
    warmup_steps: int = 50
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_interval: int = 50
    eval_batches: int = 20
    save_interval: int = 200
    use_amp: bool = True
    device: str = "auto"
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {self.max_steps}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        payload = dict(data)
        if "betas" in payload and isinstance(payload["betas"], list):
            payload["betas"] = tuple(payload["betas"])
        return cls(**payload)


@dataclass
class GenerationConfig:
    """Autoregressive text generation hyperparameters."""

    max_new_tokens: int = 120
    temperature: float = 0.8
    top_k: int | None = 40
    top_p: float | None = 0.9
    seed: int | None = 42

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive or None")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0] or None")
