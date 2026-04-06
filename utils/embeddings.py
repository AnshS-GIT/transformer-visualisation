"""Educational token embeddings and sinusoidal positional encoding (Phase 3)."""

from __future__ import annotations

import numpy as np


def token_embeddings_from_ids(
    token_ids: list[int],
    vocab_size: int,
    d_model: int,
) -> np.ndarray:
    """
    Deterministic random embedding table (vocab_size, d_model) and lookup by token_ids.
    Returns array of shape (sequence_length, d_model).

    Uses ``np.random.seed(42)`` for reproducibility.
    """
    np.random.seed(42)
    table = np.random.randn(vocab_size, d_model).astype(np.float64)
    ids = np.asarray(token_ids, dtype=np.int64)
    return table[ids]


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """
    Standard transformer sinusoidal PE of shape (seq_len, d_model).

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    pe = np.zeros((seq_len, d_model), dtype=np.float64)
    if seq_len == 0 or d_model == 0:
        return pe

    position = np.arange(seq_len, dtype=np.float64)[:, np.newaxis]
    # i = 0, 2, ... for pairs; div_term matches "Attention is All You Need" implementation
    div_term = np.exp(
        np.arange(0, d_model, 2, dtype=np.float64) * (-np.log(10000.0) / d_model)
    )
    pe[:, 0::2] = np.sin(position * div_term)
    n_cos = pe[:, 1::2].shape[1]
    pe[:, 1::2] = np.cos(position * div_term[:n_cos])
    return pe
