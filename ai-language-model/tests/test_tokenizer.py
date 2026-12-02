"""Unit tests for Character-level and BPE tokenizers."""

from pathlib import Path

import pytest

from tokenizer import BPETokenizer, CharTokenizer


def test_char_tokenizer_roundtrip_and_unknowns(tmp_path: Path) -> None:
    corpus = "hello world! hello neural net."
    tok = CharTokenizer.train(corpus)

    ids = tok.encode("hello world!", add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.decode(ids, skip_special_tokens=True) == "hello world!"

    # Character unseen during training maps to UNK
    unk_ids = tok.encode("hello ?")
    assert tok.unk_id in unk_ids

    save_file = tmp_path / "char_tok.json"
    tok.save(save_file)
    reloaded = CharTokenizer.load(save_file)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode("hello world!") == tok.encode("hello world!")


def test_bpe_tokenizer_compression_and_roundtrip(tmp_path: Path) -> None:
    corpus = (
        "the neural network learns patterns. "
        "the neural network predicts the next token. "
        "the language model generates coherent text.\n"
    ) * 10

    tok = BPETokenizer.train(corpus, vocab_size=300, min_freq=2)
    assert 260 < tok.vocab_size <= 300

    sample = "the neural network predicts the next token — cleanly!\n"
    encoded = tok.encode(sample, add_bos=True, add_eos=True)
    assert encoded[0] == tok.bos_id
    assert encoded[-1] == tok.eos_id
    # BPE should compress repeated words into fewer tokens than raw UTF-8 bytes
    assert len(encoded) - 2 < len(sample.encode("utf-8"))
    assert tok.decode(encoded, skip_special_tokens=True) == sample

    save_file = tmp_path / "bpe_tok.json"
    tok.save(save_file)
    reloaded = BPETokenizer.load(save_file)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)


def test_tokenizer_validation_errors() -> None:
    with pytest.raises(ValueError):
        CharTokenizer.train("")
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=100)
