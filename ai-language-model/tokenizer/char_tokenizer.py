"""Character-level tokenizer implemented from scratch."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizer.base import SPECIAL_TOKENS, BaseTokenizer


class CharTokenizer(BaseTokenizer):
    """Maps every unique character in a training corpus to a unique integer ID.

    Special tokens (<PAD>, <UNK>, <BOS>, <EOS>) occupy IDs 0..3 so they remain
    consistent across corpora.
    """

    def __init__(self, stoi: dict[str, int] | None = None) -> None:
        if stoi is None:
            stoi = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.stoi: dict[str, int] = dict(stoi)
        self.itos: dict[int, str] = {idx: tok for tok, idx in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.eos_token]

    @classmethod
    def train(cls, text: str) -> CharTokenizer:
        """Build vocabulary from all unique characters in `text`."""
        if not text:
            raise ValueError("Cannot train CharTokenizer on empty text.")

        stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        for ch in sorted(set(text)):
            if ch not in stoi:
                stoi[ch] = len(stoi)
        return cls(stoi=stoi)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        unk = self.unk_id
        for ch in text:
            ids.append(self.stoi.get(ch, unk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        special = set(SPECIAL_TOKENS)
        chars: list[str] = []
        for idx in ids:
            tok = self.itos.get(int(idx), self.unk_token)
            if skip_special_tokens and tok in special:
                continue
            chars.append(tok)
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "CharTokenizer",
            "stoi": self.stoi,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        if payload.get("type") != "CharTokenizer":
            raise ValueError(f"Unexpected tokenizer type: {payload.get('type')}")
        return cls(stoi=payload["stoi"])
