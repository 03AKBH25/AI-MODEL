"""Multi-head causal self-attention implemented from scratch in PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config.model_config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head masked self-attention for autoregressive language modeling.

    Each token attends only to itself and earlier positions in the sequence
    via an upper-triangular future mask (`causal_mask`).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.d_model = config.d_model
        self.head_dim = config.head_dim

        # Separate Q, K, V projections keep the matrix equations explicit.
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask of shape (1, 1, block_size, block_size):
        # 1 = allowed to attend, 0 = masked future position.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(
        self, x: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, channels = x.shape
        if seq_len > self.causal_mask.size(-1):
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds block_size ({self.causal_mask.size(-1)})."
            )

        # Project and reshape to (B, n_head, T, head_dim)
        q = self.q_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention: (B, n_head, T, head_dim) @ (B, n_head, head_dim, T)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * scale

        # Prevent tokens from peeking at future positions
        allowed = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~allowed, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights_dropped = self.attn_dropout(attn_weights)

        # Weighted sum of value vectors -> (B, n_head, T, head_dim)
        context = attn_weights_dropped @ v
        # Concatenate heads back to (B, T, d_model)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, channels)

        out = self.resid_dropout(self.out_proj(context))
        if return_weights:
            return out, attn_weights
        return out
