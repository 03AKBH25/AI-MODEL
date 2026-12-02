"""Base interface for tokenizers built from scratch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


SPECIAL_TOKENS: tuple[str, ...] = ("<PAD>", "<UNK>", "<BOS>", "<EOS>")


class BaseTokenizer(ABC):
    """Minimal abstract interface shared by Character and BPE tokenizers."""

    pad_token: str = "<PAD>"
    unk_token: str = "<UNK>"
    bos_token: str = "<BOS>"
    eos_token: str = "<EOS>"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total number of tokens in the vocabulary."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        """Token ID for padding."""

    @property
    @abstractmethod
    def unk_id(self) -> int:
        """Token ID for unknown tokens."""

    @property
    @abstractmethod
    def bos_id(self) -> int:
        """Token ID for beginning-of-sequence."""

    @property
    @abstractmethod
    def eos_id(self) -> int:
        """Token ID for end-of-sequence."""

    @abstractmethod
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Convert text into a list of integer token IDs."""

    @abstractmethod
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Convert a list of integer token IDs back into text."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist tokenizer vocabulary/merges to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> BaseTokenizer:
        """Load a previously saved tokenizer from disk."""
