"""Educational multi-head self-attention (Phase 5)."""

from __future__ import annotations

import numpy as np

from transformer_studio.attention import softmax_stable_rowwise


def multi_head_self_attention(
    X: np.ndarray,
    num_heads: int,
) -> dict[str, np.ndarray | list[np.ndarray]]:
    """
    X: (sequence_length, d_model). Requires d_model % num_heads == 0.

    Per head h: np.random.seed(42 + h), Wq/Wk/Wv are (d_model, head_dim).
    Scaled dot-product attention with d_k = head_dim.
    Concatenate head outputs along last dim, then Wo @ ... as merged_output = concat @ Wo.
    """
    X = np.asarray(X, dtype=np.float64)
    seq_len, d_model = X.shape
    head_dim = d_model // num_heads

    head_weights: list[np.ndarray] = []
    head_outputs: list[np.ndarray] = []

    for h in range(num_heads):
        np.random.seed(42 + h)
        wq = np.random.randn(d_model, head_dim)
        wk = np.random.randn(d_model, head_dim)
        wv = np.random.randn(d_model, head_dim)

        q = X @ wq
        k = X @ wk
        v = X @ wv

        scale = np.sqrt(float(head_dim))
        scores = (q @ k.T) / scale
        weights = softmax_stable_rowwise(scores)
        out = weights @ v

        head_weights.append(weights)
        head_outputs.append(out)

    concat_heads = np.concatenate(head_outputs, axis=1)

    np.random.seed(42 + num_heads)
    wo = np.random.randn(d_model, d_model)
    merged_output = concat_heads @ wo

    return {
        "head_weights": head_weights,
        "head_outputs": head_outputs,
        "concat_heads": concat_heads,
        "merged_output": merged_output,
    }


def mean_pairwise_attention_diversity(head_weights: list[np.ndarray]) -> float:
    """Mean absolute difference between all distinct pairs of head weight matrices."""
    n = len(head_weights)
    if n < 2:
        return 0.0
    diffs: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            diffs.append(float(np.mean(np.abs(head_weights[i] - head_weights[j]))))
    return float(np.mean(diffs))
