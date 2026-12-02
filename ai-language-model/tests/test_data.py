"""Unit tests for data loading, cleaning, splitting, and batch generation."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from data import (
    LanguageModelDataset,
    clean_text,
    encode_corpus,
    get_random_batch,
    load_csv_column,
    load_encoded_corpus,
    prepare_splits,
    train_val_split,
)
from tokenizer import CharTokenizer


def test_clean_text_and_split() -> None:
    raw = "Hello   world!\r\n\r\n\r\nNext   line.  \r\n"
    cleaned = clean_text(raw)
    assert cleaned == "Hello world!\n\nNext line."

    train_s, val_s = train_val_split("a" * 90 + "b" * 10, train_ratio=0.9)
    assert len(train_s) == 90
    assert len(val_s) == 10


def test_dataset_and_batch_shift() -> None:
    corpus = "abcdefghijklmnopqrstuvwxyz " * 10
    tok = CharTokenizer.train(corpus)
    splits = prepare_splits(corpus, tok, train_ratio=0.8)

    ds = LanguageModelDataset(splits["train"], block_size=16, stride=4)
    assert len(ds) > 0
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    assert torch.equal(x[1:], y[:-1])

    gen = torch.Generator().manual_seed(123)
    bx, by = get_random_batch(splits["train"], block_size=16, batch_size=4, device="cpu", generator=gen)
    assert bx.shape == (4, 16)
    assert by.shape == (4, 16)
    assert torch.equal(bx[:, 1:], by[:, :-1])


def test_save_and_load_encoded_and_csv(tmp_path: Path) -> None:
    csv_path = tmp_path / "docs.csv"
    pd.DataFrame({"text": ["first line", "second line"]}).to_csv(csv_path, index=False)
    joined = load_csv_column(csv_path, column="text")
    assert "first line" in joined and "second line" in joined

    tok = CharTokenizer.train(joined)
    npy_path = tmp_path / "tokens.npy"
    tensor_out = encode_corpus(joined, tok, save_path=npy_path)
    loaded = load_encoded_corpus(npy_path)
    assert torch.equal(tensor_out, loaded)


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        train_val_split("short", train_ratio=0.9)
    with pytest.raises(ValueError):
        LanguageModelDataset(torch.arange(10), block_size=10)
