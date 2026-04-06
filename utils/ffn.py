"""Feed-forward sublayer, residuals, and layer norm for one encoder block (Phase 6)."""

from __future__ import annotations

import numpy as np


def layer_norm_rows(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-token (row) normalization: (x - mean) / (std + eps)."""
    x = np.asarray(x, dtype=np.float64)
    mean = np.mean(x, axis=-1, keepdims=True)
    std = np.std(x, axis=-1, keepdims=True)
    return (x - mean) / (std + eps)


def forward_encoder_block(
    combined_embeddings: np.ndarray,
    multihead_merged_output: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Full encoder block after multi-head merge:
    1. residual_1 = combined + mh_out
    2. residual_norm_1 = layer_norm(residual_1)
    3. FFN with seed 123, hidden_dim = 2 * d_model
    4. residual_2 = residual_norm_1 + ffn_output
    5. final_encoder_output = layer_norm(residual_2)
    """
    x0 = np.asarray(combined_embeddings, dtype=np.float64)
    mh = np.asarray(multihead_merged_output, dtype=np.float64)
    seq_len, d_model = x0.shape

    residual_1 = x0 + mh
    residual_norm_1 = layer_norm_rows(residual_1)

    hidden_dim = 2 * d_model
    np.random.seed(123)
    w1 = np.random.randn(d_model, hidden_dim)
    w2 = np.random.randn(hidden_dim, d_model)

    ffn_hidden = np.maximum(0.0, residual_norm_1 @ w1)
    ffn_output = ffn_hidden @ w2

    residual_2 = residual_norm_1 + ffn_output
    final_encoder_output = layer_norm_rows(residual_2)

    return {
        "residual_1": residual_1,
        "residual_norm_1": residual_norm_1,
        "ffn_hidden": ffn_hidden,
        "ffn_output": ffn_output,
        "residual_2": residual_2,
        "final_encoder_output": final_encoder_output,
    }
