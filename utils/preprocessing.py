"""Text cleaning and educational tokenization for Phase 2."""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Literal

TokenizationMode = Literal["Word", "Character", "Subword"]


def clean_text(raw: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = raw.lower()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(cleaned: str, mode: TokenizationMode) -> list[str]:
    """Split cleaned text according to the selected educational mode."""
    if mode == "Word":
        return [w for w in cleaned.split() if w]

    if mode == "Character":
        return [ch for ch in cleaned if not ch.isspace()]

    # Subword: words with length > 5 split into prefix + "##" + suffix (last 3 chars)
    tokens: list[str] = []
    for word in cleaned.split():
        if not word:
            continue
        if len(word) <= 5:
            tokens.append(word)
        else:
            split_at = len(word) - 3
            prefix, suffix = word[:split_at], word[split_at:]
            tokens.append(prefix)
            tokens.append(f"##{suffix}")
    return tokens


def build_vocab_and_ids(tokens: list[str]) -> tuple[dict[str, int], list[int]]:
    """First-occurrence order: assign ids 0..V-1, then map sequence to ids."""
    vocab: dict[str, int] = {}
    next_id = 0
    for t in tokens:
        if t not in vocab:
            vocab[t] = next_id
            next_id += 1
    token_ids = [vocab[t] for t in tokens]
    return vocab, token_ids


def token_frequencies(tokens: list[str]) -> list[tuple[str, int]]:
    """Descending frequency, then token for stability."""
    counts = Counter(tokens)
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))
