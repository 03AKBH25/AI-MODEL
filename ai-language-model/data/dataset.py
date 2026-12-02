"""Data loading, text normalization, splitting, and batch generation."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from tokenizer.base import BaseTokenizer


def clean_text(text: str, lowercase: bool = False) -> str:
    """Normalize raw text while preserving meaningful line breaks and punctuation."""
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")

    # Normalize Unicode compatibility characters (e.g., smart quotes/ligatures -> standard)
    normalized = unicodedata.normalize("NFKC", text)
    # Standardize line endings to Unix '\n'
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing spaces on lines and collapse 3+ consecutive newlines into 2
    lines = [line.rstrip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned.strip()


def load_text_file(path: str | Path) -> str:
    """Load raw UTF-8 text from a local file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    return file_path.read_text(encoding="utf-8")


def load_csv_column(
    path: str | Path, column: str = "text", separator: str = "\n\n"
) -> str:
    """Load text documents from a CSV column using Pandas."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    df = pd.read_csv(file_path)
    if column not in df.columns:
        raise ValueError(
            f"Column '{column}' not found in {file_path}. Available: {list(df.columns)}"
        )
    series = df[column].dropna().astype(str)
    return separator.join(series.tolist())


def load_hf_dataset(
    dataset_name: str,
    split: str = "train",
    text_column: str = "text",
    max_rows: int | None = 5000,
    separator: str = "\n\n",
) -> str:
    """Optional Hugging Face `datasets` loader (requires `datasets` package)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional package 'datasets' is not installed. "
            "Install it with `pip install datasets` or use a local .txt/.csv file."
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    if max_rows is not None:
        ds = ds.select(range(min(max_rows, len(ds))))
    if text_column not in ds.column_names:
        raise ValueError(
            f"Column '{text_column}' not in dataset. Available: {ds.column_names}"
        )
    return separator.join(str(row[text_column]) for row in ds if row[text_column])


def train_val_split(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    """Split text sequentially into train and validation partitions.

    Sequential splitting avoids leaking exact overlapping contexts from the
    validation set into training.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0.0, 1.0), got {train_ratio}")
    if len(text) < 20:
        raise ValueError("Text corpus is too short to split into train and validation sets.")

    split_idx = int(len(text) * train_ratio)
    train_text = text[:split_idx]
    val_text = text[split_idx:]
    if not train_text or not val_text:
        raise ValueError("Split produced an empty train or validation partition.")
    return train_text, val_text


def encode_corpus(
    text: str,
    tokenizer: BaseTokenizer,
    save_path: str | Path | None = None,
) -> torch.Tensor:
    """Encode a text corpus into a compact 1D CPU int64 tensor."""
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ValueError("Encoded corpus must contain at least 2 tokens.")
    arr = np.asarray(ids, dtype=np.int64)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, arr)
    return torch.from_numpy(arr)


def load_encoded_corpus(path: str | Path) -> torch.Tensor:
    """Load a previously saved `.npy` token-ID array onto CPU memory."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Encoded corpus file not found: {in_path}")
    arr = np.load(in_path)
    return torch.from_numpy(arr.astype(np.int64, copy=False))


class LanguageModelDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Map-style PyTorch Dataset generating (input, target) sequences for next-token prediction.

    For a starting index `start`, returns:
    - x = tokens[start : start + block_size]
    - y = tokens[start + 1 : start + block_size + 1]
    """

    def __init__(
        self,
        token_ids: torch.Tensor,
        block_size: int,
        stride: int | None = None,
    ) -> None:
        if token_ids.ndim != 1:
            raise ValueError(f"Expected 1D token tensor, got shape {tuple(token_ids.shape)}")
        if len(token_ids) <= block_size:
            raise ValueError(
                f"Token sequence length ({len(token_ids)}) must exceed block_size ({block_size})."
            )
        self.token_ids = token_ids
        self.block_size = block_size
        self.stride = stride if stride is not None else max(1, block_size // 2)
        self.starts = list(range(0, len(token_ids) - block_size, self.stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.starts[idx]
        chunk = self.token_ids[start : start + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def get_random_batch(
    token_ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random mini-batch directly onto `device` with minimal memory overhead.

    Keeps the full dataset in CPU RAM and transfers only `(batch_size, block_size)`
    slices to GPU VRAM.
    """
    max_start = len(token_ids) - block_size
    if max_start <= 0:
        raise ValueError(
            f"Token sequence length ({len(token_ids)}) must exceed block_size ({block_size})."
        )
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([token_ids[i : i + block_size] for i in starts])
    y = torch.stack([token_ids[i + 1 : i + block_size + 1] for i in starts])

    target_device = torch.device(device)
    if target_device.type == "cuda":
        x = x.pin_memory().to(target_device, non_blocking=True)
        y = y.pin_memory().to(target_device, non_blocking=True)
    else:
        x = x.to(target_device)
        y = y.to(target_device)
    return x, y


def prepare_splits(
    raw_text: str,
    tokenizer: BaseTokenizer,
    train_ratio: float = 0.9,
    lowercase: bool = False,
) -> dict[Literal["train", "val"], torch.Tensor]:
    """Convenience helper: clean raw text, split, and encode both partitions."""
    cleaned = clean_text(raw_text, lowercase=lowercase)
    train_text, val_text = train_val_split(cleaned, train_ratio=train_ratio)
    return {
        "train": encode_corpus(train_text, tokenizer),
        "val": encode_corpus(val_text, tokenizer),
    }
