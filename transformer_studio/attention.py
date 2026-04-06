"""Educational single-head scaled dot-product self-attention."""

from __future__ import annotations

import numpy as np


def softmax_stable_rowwise(scores: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis (rows = query positions)."""
    x = np.asarray(scores, dtype=np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def single_head_self_attention(X: np.ndarray) -> dict[str, np.ndarray]:
    """
    X: (sequence_length, embedding_dim).

    Wq, Wk, Wv are (d_model, d_model), seeded with np.random.seed(42).
    scores = (Q @ K.T) / sqrt(d_k), d_k = embedding_dim.
    """
    X = np.asarray(X, dtype=np.float64)
    _, d_model = X.shape

    np.random.seed(42)
    wq = np.random.randn(d_model, d_model)
    wk = np.random.randn(d_model, d_model)
    wv = np.random.randn(d_model, d_model)

    queries = X @ wq
    keys = X @ wk
    values = X @ wv

    scale = np.sqrt(float(d_model))
    attention_scores = (queries @ keys.T) / scale
    attention_weights = softmax_stable_rowwise(attention_scores)
    attention_output = attention_weights @ values

    return {
        "queries": queries,
        "keys": keys,
        "values": values,
        "attention_scores": attention_scores,
        "attention_weights": attention_weights,
        "attention_output": attention_output,
    }
