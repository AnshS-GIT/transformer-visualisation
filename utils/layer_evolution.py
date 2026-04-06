"""Stacked encoder layer simulation and analysis (Phase 7)."""

from __future__ import annotations

import numpy as np

from transformer_studio.encoder_block import layer_norm_rows


def simulate_layer_stack(initial: np.ndarray, num_layers: int) -> np.ndarray:
    """
    Starting from final encoder output, apply `num_layers` lightweight refinements:

        layer_out = layer_norm(prev + tanh(prev @ W))

    with ``np.random.seed(100 + layer_idx)`` and W shape (d_model, d_model).

    Returns history of shape (num_layers, seq_len, d_model); index ``i`` is layer i output.
    """
    prev = np.asarray(initial, dtype=np.float64)
    seq_len, d_model = prev.shape
    history = np.zeros((num_layers, seq_len, d_model), dtype=np.float64)

    for layer_idx in range(num_layers):
        np.random.seed(100 + layer_idx)
        w = np.random.randn(d_model, d_model)
        delta = np.tanh(prev @ w)
        layer_out = layer_norm_rows(prev + delta)
        history[layer_idx] = layer_out
        prev = layer_out

    return history


def mean_layer_vectors(history: np.ndarray) -> np.ndarray:
    """Mean over sequence per layer: (num_layers, d_model)."""
    return np.mean(history, axis=1)


def layer_cosine_similarity_matrix(history: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity between mean layer vectors."""
    m = mean_layer_vectors(history)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    m_n = m / (norms + 1e-12)
    return m_n @ m_n.T


def mean_token_norm_per_layer(history: np.ndarray) -> np.ndarray:
    """For each layer, mean L2 norm across tokens."""
    # history: (L, seq, d)
    norms = np.linalg.norm(history, axis=2)
    return np.mean(norms, axis=1)
