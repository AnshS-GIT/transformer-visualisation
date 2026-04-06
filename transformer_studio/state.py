"""Session state initialization for Transformer Learning Studio."""

from __future__ import annotations

import streamlit as st


def init_session_state() -> None:
    """Initialize session keys with safe empty placeholders for future phases."""
    defaults: dict[str, object] = {
        "tokens": [],
        "cleaned_text": "",
        "vocab": {},
        "token_ids": [],
        "embeddings": None,
        "positional_encoding": None,
        "combined_embeddings": None,
        "queries": None,
        "keys": None,
        "values": None,
        "attention_scores": None,
        "attention_weights": None,
        "attention_output": None,
        "multihead_weights": None,
        "multihead_outputs": None,
        "multihead_merged_output": None,
        "residual_1": None,
        "residual_norm_1": None,
        "ffn_output": None,
        "residual_2": None,
        "final_encoder_output": None,
        "layer_outputs": [],
        "layer_outputs_history": None,
        "selected_token": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
