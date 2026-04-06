"""
Transformer Learning Studio — Phase 1 application shell.

Entry point: `streamlit run app.py`
"""

from __future__ import annotations

import streamlit as st

# Load and verify core dependencies for future visualization phases
import transformer_studio.imports as _studio_imports  # noqa: F401

from transformer_studio.state import init_session_state
from transformer_studio.ui import (
    render_attention_tab,
    render_embedding_tab,
    render_explainability_tab,
    render_ffn_tab,
    render_header,
    render_layer_evolution_tab,
    render_multihead_tab,
    render_preprocessing_tab,
    render_residual_tab,
    render_sidebar,
)


def main() -> None:
    st.set_page_config(
        page_title="Transformer Learning Studio",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    render_header()

    config = render_sidebar()
    st.session_state["app_config"] = config

    st.divider()

    (
        tab_pre,
        tab_emb,
        tab_self,
        tab_mh,
        tab_ffn,
        tab_res,
        tab_layer,
        tab_expl,
    ) = st.tabs(
        [
            "Text Preprocessing",
            "Embeddings + Position",
            "Self Attention",
            "Multi Head Attention",
            "Feed Forward",
            "Residual + Norm",
            "Layer Evolution",
            "Explainability",
        ]
    )

    with tab_pre:
        render_preprocessing_tab(config)
    with tab_emb:
        render_embedding_tab(config)
    with tab_self:
        render_attention_tab(config)
    with tab_mh:
        render_multihead_tab(config)
    with tab_ffn:
        render_ffn_tab(config)
    with tab_res:
        render_residual_tab(config)
    with tab_layer:
        render_layer_evolution_tab(config)
    with tab_expl:
        render_explainability_tab()

    st.caption("Built for interactive transformer learning and explainability")


if __name__ == "__main__":
    main()
