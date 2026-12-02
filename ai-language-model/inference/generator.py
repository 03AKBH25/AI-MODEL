"""Autoregressive inference engine with temperature, top-k, and top-p sampling."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from config.model_config import GenerationConfig
from model.transformer import DecoderOnlyTransformer
from tokenizer.base import BaseTokenizer
from tokenizer.bpe_tokenizer import BPETokenizer
from tokenizer.char_tokenizer import CharTokenizer
from training.checkpoint import load_checkpoint
from training.trainer import resolve_device


def load_tokenizer_by_type(tokenizer_type: str, tokenizer_path: str | Path) -> BaseTokenizer:
    """Instantiate the matching tokenizer class from checkpoint metadata."""
    if tokenizer_type == "CharTokenizer":
        return CharTokenizer.load(tokenizer_path)
    if tokenizer_type == "BPETokenizer":
        return BPETokenizer.load(tokenizer_path)
    raise ValueError(f"Unsupported tokenizer_type: {tokenizer_type}")


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a single next token ID from `(B, vocab_size)` logits."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled_logits = logits / temperature

    # Top-k filtering: retain only the k highest-scoring logits
    if top_k is not None and 0 < top_k < scaled_logits.size(-1):
        top_values, _ = torch.topk(scaled_logits, top_k, dim=-1)
        cutoff = top_values[:, [-1]]
        scaled_logits = scaled_logits.masked_fill(scaled_logits < cutoff, float("-inf"))

    # Top-p (nucleus) filtering: retain smallest set whose cumulative prob >= top_p
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Shift right so the token crossing `top_p` is still included, and always keep top-1
        sorted_remove = cumulative_probs > top_p
        sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
        sorted_remove[..., 0] = False

        indices_to_remove = torch.zeros_like(sorted_remove).scatter(
            dim=-1, index=sorted_indices, src=sorted_remove
        )
        scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(scaled_logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


class InferenceEngine:
    """Loads a trained checkpoint + tokenizer and generates text autoregressively."""

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        tokenizer: BaseTokenizer,
        device: torch.device | str = "auto",
    ) -> None:
        self.device = resolve_device(str(device))
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path | None = None,
        device: str = "auto",
    ) -> InferenceEngine:
        """Restore model and tokenizer directly from a saved training checkpoint."""
        resolved_device = resolve_device(device)
        model, meta = load_checkpoint(checkpoint_path, device=resolved_device)

        tok_type = meta["tokenizer_type"]
        tok_path = Path(tokenizer_path) if tokenizer_path else Path(meta["tokenizer_path"])
        if not tok_path.exists():
            # Try resolving relative to checkpoint parent/project root if needed
            alt_path = Path(checkpoint_path).resolve().parent.parent / meta["tokenizer_path"]
            if alt_path.exists():
                tok_path = alt_path
        tokenizer = load_tokenizer_by_type(tok_type, tok_path)
        return cls(model=model, tokenizer=tokenizer, device=resolved_device)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        stop_on_eos: bool = True,
    ) -> str:
        """Generate text autoregressively starting from `prompt`."""
        cfg = config or GenerationConfig()
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.bos_id]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        rng: torch.Generator | None = None
        if cfg.seed is not None:
            rng = torch.Generator(device=self.device).manual_seed(cfg.seed)

        block_size = self.model.config.block_size
        eos_id = self.tokenizer.eos_id

        for _ in range(cfg.max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self.model(idx_cond)
            next_token_logits = logits[:, -1, :]
            next_id = sample_next_token(
                next_token_logits,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                generator=rng,
            )
            idx = torch.cat((idx, next_id), dim=1)
            if stop_on_eos and int(next_id.item()) == eos_id:
                break

        return self.tokenizer.decode(idx[0].tolist(), skip_special_tokens=True)
