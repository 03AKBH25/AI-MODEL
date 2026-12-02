"""Byte-level Byte Pair Encoding (BPE) tokenizer implemented from scratch."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from tokenizer.base import SPECIAL_TOKENS, BaseTokenizer

# Splits text into word-like chunks (keeping leading spaces attached) and punctuation/newlines,
# preventing BPE merges from crossing word boundaries awkwardly while preserving exact text.
_PRETOKEN_PATTERN = re.compile(r" ?[A-Za-z0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _count_adjacent_pairs(
    chunk_freqs: dict[tuple[int, ...], int],
) -> Counter[tuple[int, int]]:
    """Count frequency of every adjacent token pair across weighted unique chunks."""
    pairs: Counter[tuple[int, int]] = Counter()
    for chunk, freq in chunk_freqs.items():
        if len(chunk) < 2:
            continue
        for i in range(len(chunk) - 1):
            pairs[(chunk[i], chunk[i + 1])] += freq
    return pairs


def _merge_pair_in_sequence(
    seq: tuple[int, ...], pair: tuple[int, int], new_id: int
) -> tuple[int, ...]:
    """Replace all non-overlapping occurrences of `pair` in `seq` with `new_id`."""
    merged: list[int] = []
    i = 0
    n = len(seq)
    a, b = pair
    while i < n:
        if i < n - 1 and seq[i] == a and seq[i + 1] == b:
            merged.append(new_id)
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    return tuple(merged)


class BPETokenizer(BaseTokenizer):
    """Byte-level BPE tokenizer built from scratch.

    Vocabulary layout:
    - IDs 0..255: raw UTF-8 byte values (guaranteeing zero <UNK> tokens for any Unicode text)
    - IDs 256..259: special tokens (<PAD>, <UNK>, <BOS>, <EOS>)
    - IDs 260..vocab_size-1: learned BPE merge tokens
    """

    NUM_BASE_BYTES = 256

    def __init__(
        self,
        merges: list[tuple[int, int, int]] | None = None,
    ) -> None:
        # Base byte vocabulary: id -> bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(self.NUM_BASE_BYTES)}

        # Special tokens start at ID 256
        self.special_stoi: dict[str, int] = {
            tok: self.NUM_BASE_BYTES + idx for idx, tok in enumerate(SPECIAL_TOKENS)
        }
        self.special_itos: dict[int, str] = {v: k for k, v in self.special_stoi.items()}

        # Ordered list of (left_id, right_id, merged_id)
        self.merges: list[tuple[int, int, int]] = list(merges) if merges else []
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {}
        for rank, (left, right, merged_id) in enumerate(self.merges):
            self.vocab[merged_id] = self.vocab[left] + self.vocab[right]
            self.merge_ranks[(left, right)] = (rank, merged_id)

    @property
    def vocab_size(self) -> int:
        return self.NUM_BASE_BYTES + len(SPECIAL_TOKENS) + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.special_stoi[self.unk_token]

    @property
    def bos_id(self) -> int:
        return self.special_stoi[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.special_stoi[self.eos_token]

    @classmethod
    def train(cls, text: str, vocab_size: int = 512, min_freq: int = 2) -> BPETokenizer:
        """Learn BPE merge rules from `text` up to `vocab_size`."""
        min_vocab = cls.NUM_BASE_BYTES + len(SPECIAL_TOKENS)
        if not text:
            raise ValueError("Cannot train BPETokenizer on empty text.")
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size must be at least {min_vocab} (256 bytes + {len(SPECIAL_TOKENS)} special tokens), "
                f"got {vocab_size}"
            )

        # Pre-tokenize into chunks and count unique byte-tuple frequencies
        raw_chunks = _PRETOKEN_PATTERN.findall(text)
        chunk_freqs: dict[tuple[int, ...], int] = Counter(
            tuple(chunk.encode("utf-8")) for chunk in raw_chunks if chunk
        )

        num_merges = vocab_size - min_vocab
        merges: list[tuple[int, int, int]] = []
        next_id = min_vocab

        for _ in range(num_merges):
            pair_counts = _count_adjacent_pairs(chunk_freqs)
            if not pair_counts:
                break
            best_pair, best_count = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))
            if best_count < min_freq:
                break

            merges.append((best_pair[0], best_pair[1], next_id))
            new_chunk_freqs: dict[tuple[int, ...], int] = {}
            for chunk, freq in chunk_freqs.items():
                if len(chunk) >= 2:
                    updated = _merge_pair_in_sequence(chunk, best_pair, next_id)
                else:
                    updated = chunk
                new_chunk_freqs[updated] = new_chunk_freqs.get(updated, 0) + freq
            chunk_freqs = new_chunk_freqs
            next_id += 1

        return cls(merges=merges)

    def _encode_chunk(self, chunk_bytes: bytes) -> list[int]:
        """Encode a single pre-tokenized byte chunk using learned merge priorities."""
        if not chunk_bytes:
            return []
        ids = list(chunk_bytes)
        if len(ids) < 2 or not self.merge_ranks:
            return ids

        while len(ids) >= 2:
            best_pair: tuple[int, int] | None = None
            best_rank = float("inf")
            best_merged_id = -1

            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = self.merge_ranks.get(pair)
                if info is not None and info[0] < best_rank:
                    best_rank = info[0]
                    best_pair = pair
                    best_merged_id = info[1]

            if best_pair is None:
                break
            ids = list(_merge_pair_in_sequence(tuple(ids), best_pair, best_merged_id))

        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)

        for chunk in _PRETOKEN_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        byte_parts: list[bytes] = []
        for idx in ids:
            idx_int = int(idx)
            if idx_int in self.special_itos:
                if not skip_special_tokens:
                    byte_parts.append(self.special_itos[idx_int].encode("utf-8"))
                continue
            token_bytes = self.vocab.get(idx_int)
            if token_bytes is not None:
                byte_parts.append(token_bytes)
        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def token_to_repr(self, token_id: int) -> str:
        """Human-readable representation of a token ID for inspection."""
        if token_id in self.special_itos:
            return self.special_itos[token_id]
        raw = self.vocab.get(token_id, b"")
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "BPETokenizer",
            "merges": [list(m) for m in self.merges],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if payload.get("type") != "BPETokenizer":
            raise ValueError(f"Unexpected tokenizer type: {payload.get('type')}")
        merges = [tuple(m) for m in payload["merges"]]
        return cls(merges=merges)  # type: ignore[arg-type]
