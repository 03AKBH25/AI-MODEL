"""Complete decoder-only Transformer language model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import ModelConfig
from model.layers import TransformerBlock


class DecoderOnlyTransformer(nn.Module):
    """GPT-style autoregressive decoder-only Transformer built from scratch."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.token_emb.weight

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layer) as in GPT-2
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("ffn.net.2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits and optional cross-entropy loss.

        Args:
            idx: Integer token IDs of shape `(B, T)` where `T <= block_size`.
            targets: Optional shifted target token IDs of shape `(B, T)`.
        """
        if idx.ndim != 2:
            raise ValueError(f"Expected 2D input tensor (B, T), got shape {tuple(idx.shape)}")
        _, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds model block_size ({self.config.block_size})."
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
        tok_vectors = self.token_emb(idx)
        pos_vectors = self.pos_emb(positions)
        x = self.emb_dropout(tok_vectors + pos_vectors)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count unique model parameters (correctly deduplicating tied weights)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        return total

    def get_optimizer_param_groups(self, weight_decay: float) -> list[dict[str, object]]:
        """Apply weight decay only to 2D+ weight matrices, excluding biases and LayerNorm."""
        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        seen: set[int] = set()

        for p in self.parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.dim() >= 2:
                decay_params.append(p)
            else:
                no_decay_params.append(p)

        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
