"""UI layout: header, sidebar, and tab panels (Phase 1 placeholders)."""

from __future__ import annotations

import html
import math
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from utils.attention import single_head_self_attention
from utils.ffn import forward_encoder_block
from utils.layer_evolution import (
    layer_cosine_similarity_matrix,
    mean_token_norm_per_layer,
    simulate_layer_stack,
)
from utils.multihead import (
    mean_pairwise_attention_diversity,
    multi_head_self_attention,
)
from utils.embeddings import (
    sinusoidal_positional_encoding,
    token_embeddings_from_ids,
)
from utils.preprocessing import (
    TokenizationMode,
    build_vocab_and_ids,
    clean_text,
    token_frequencies,
    tokenize,
)
from utils.explainability import (
    compute_token_importance,
    compute_strongest_relationships,
    compute_attention_entropy,
    export_insights_csv,
)


def render_header() -> None:
    """Main title, subtitle, and short conceptual overview."""
    st.title("🧠 Transformer Learning Studio")
    st.markdown(
        "*Interactive visualization platform for tokenization, embeddings, attention, "
        "and layer evolution*"
    )
    st.markdown(
        """
Transformers turn discrete tokens into **dense vectors**, then repeatedly **recombine**
information across positions using attention so each token becomes a **context-aware**
representation—refined layer by layer for downstream tasks.
        """.strip()
    )


def render_sidebar() -> dict[str, Any]:
    """Sidebar controls; returns a configuration dictionary for future phases."""
    with st.sidebar:
        st.header("Controls")

        input_text = st.text_area(
            "Enter input text",
            value="The cat sat on the mat because it was tired.",
            height=120,
        )

        tokenization_type = st.selectbox(
            "Tokenization type",
            options=["Word", "Subword", "Character"],
            index=0,
        )

        num_layers = st.slider("Number of layers", min_value=1, max_value=8, value=4)
        num_heads = st.slider("Attention heads", min_value=1, max_value=8, value=4)
        embedding_dim = st.slider(
            "Embedding dimension",
            min_value=8,
            max_value=256,
            value=64,
            step=8,
        )

        show_attention_maps = st.checkbox("Show attention maps", value=True)
        show_residual_connections = st.checkbox("Show residual connections", value=True)
        animate_token_flow = st.checkbox("Animate token flow", value=False)

        visualization_mode = st.selectbox(
            "Visualization mode",
            options=["Educational", "Debug", "Research"],
            index=0,
        )

    return {
        "input_text": input_text,
        "tokenization_type": tokenization_type,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "embedding_dim": embedding_dim,
        "show_attention_maps": show_attention_maps,
        "show_residual_connections": show_residual_connections,
        "animate_token_flow": animate_token_flow,
        "visualization_mode": visualization_mode,
    }


def _render_tab_shell(tab_name: str, future_summary: str) -> Any:
    """Shared pattern: subheader, two-line future description, info, empty placeholder."""
    st.subheader(tab_name)
    st.markdown(future_summary)
    st.info("Phase implementation pending")
    return st.empty()


def render_preprocessing_tab(config: dict[str, Any]) -> None:
    """Clean input, tokenize by sidebar mode, sync session state, and visualize."""
    st.subheader("Text Preprocessing")

    original = config.get("input_text") or ""
    mode = config.get("tokenization_type", "Word")
    if mode not in ("Word", "Character", "Subword"):
        mode = "Word"
    mode_typed: TokenizationMode = mode  # type: ignore[assignment]

    cleaned = clean_text(original)
    tokens = tokenize(cleaned, mode_typed)
    vocab, token_ids = build_vocab_and_ids(tokens)

    st.session_state.tokens = tokens
    st.session_state.cleaned_text = cleaned
    st.session_state.vocab = vocab
    st.session_state.token_ids = token_ids

    # --- Section 1: Original vs cleaned ---
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Text")
        st.code(original if original else "(empty)", language=None)
    with c2:
        st.subheader("Cleaned Text")
        st.code(cleaned if cleaned else "(empty)", language=None)

    st.divider()

    # --- Section 2: Tokens ---
    st.subheader("Tokens")
    st.metric("Token count", len(tokens))
    st.write(tokens)

    if tokens:
        badge_html = "".join(
            "<span style='display:inline-block;background:#e8eef5;padding:4px 10px;"
            "margin:4px 6px 4px 0;border-radius:8px;font-family:ui-monospace,monospace;"
            "border:1px solid #b8c9dc;font-size:0.9rem;'>"
            f"{html.escape(t)}</span>"
            for t in tokens
        )
        st.markdown("**Token boxes**")
        st.html(f"<div style='line-height:2.2;'>{badge_html}</div>")
    else:
        st.caption("No tokens after preprocessing — try adding text in the sidebar.")

    st.divider()

    # --- Section 3: Token IDs ---
    st.subheader("Token → ID mapping")
    id_df = pd.DataFrame({"token": tokens, "token_id": token_ids})
    st.dataframe(id_df, use_container_width=True, hide_index=True)

    st.divider()

    # --- Section 4: Vocabulary analysis ---
    st.subheader("Vocabulary analysis")
    st.metric("Vocabulary size (unique tokens)", len(vocab))

    freq_rows = token_frequencies(tokens)
    freq_df = pd.DataFrame(freq_rows, columns=["token", "count"])
    st.dataframe(freq_df, use_container_width=True, hide_index=True)

    if freq_rows:
        top_n = min(15, len(freq_rows))
        top = freq_rows[:top_n]
        top_tokens = [t for t, _ in top]
        top_counts = [c for _, c in top]
        fig = go.Figure(
            go.Bar(
                x=top_counts,
                y=top_tokens,
                orientation="h",
                marker_color="#4c78a8",
            )
        )
        fig.update_layout(
            title="Top token frequencies",
            xaxis_title="count",
            yaxis_title="",
            margin=dict(l=8, r=8, t=40, b=8),
            height=max(280, 40 + top_n * 28),
            showlegend=False,
            template="plotly_white",
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig, use_container_width=True)

        top_token, top_count = freq_rows[0]
        st.metric("Most frequent token", f"`{top_token}`", delta=f"{top_count} occurrences")
    else:
        st.caption("No frequency data for an empty sequence.")

    st.divider()

    # --- Section 5: Educational ---
    st.info(
        "Transformers first convert text into discrete tokens before mapping them into embeddings."
    )
    st.info(
        "**What to observe:** different tokenization strategies change sequence length and "
        "vocabulary size."
    )


def render_embedding_tab(config: dict[str, Any]) -> None:
    """Token embeddings, sinusoidal PE, combined vectors, and PCA token space."""
    st.subheader("Embeddings + Position")

    tokens = list(st.session_state.get("tokens") or [])
    token_ids = list(st.session_state.get("token_ids") or [])
    if not tokens or not token_ids:
        st.warning("Please generate tokens in the preprocessing tab first.")
        return

    seq_len = min(len(tokens), len(token_ids))
    tokens = tokens[:seq_len]
    token_ids = token_ids[:seq_len]

    d_model = int(
        config.get("embedding_dimension", config.get("embedding_dim", 64))
    )

    vocab = st.session_state.get("vocab") or {}
    vocab_size = max(len(vocab), max(token_ids) + 1)

    emb = token_embeddings_from_ids(token_ids, vocab_size, d_model)
    pe = sinusoidal_positional_encoding(seq_len, d_model)
    combined = emb + pe

    st.session_state.embeddings = emb
    st.session_state.positional_encoding = pe
    st.session_state.combined_embeddings = combined

    shape_str = f"({seq_len}, {d_model})"
    y_tick_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    # --- Section 1: Embedding shapes ---
    st.markdown("### Embedding shapes")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Sequence length", seq_len)
    col_b.metric("Embedding dimension", d_model)
    col_c.metric("Combined tensor shape", shape_str)

    st.divider()

    dim_labels = [f"d{i}" for i in range(d_model)]

    # --- Section 2: Raw embedding heatmap ---
    st.markdown("### Token embedding heatmap")
    fig_emb = go.Figure(
        data=go.Heatmap(
            z=emb,
            x=dim_labels,
            y=y_tick_labels,
            colorscale="Blues",
            colorbar=dict(title="value"),
        )
    )
    fig_emb.update_layout(
        title="Token Embedding Heatmap",
        xaxis_title="embedding dimensions",
        yaxis_title="tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=48, b=8),
        height=max(320, 40 + seq_len * 28),
        template="plotly_white",
    )
    st.plotly_chart(fig_emb, use_container_width=True)

    st.divider()

    # --- Section 3: Positional encoding (first 8 dims) ---
    st.markdown("### Positional encoding patterns")
    n_lines = min(8, d_model)
    fig_pe = go.Figure()
    positions = np.arange(seq_len)
    for i in range(n_lines):
        fig_pe.add_trace(
            go.Scatter(
                x=positions,
                y=pe[:, i],
                mode="lines",
                name=f"dim {i}",
            )
        )
    fig_pe.update_layout(
        title="Sinusoidal Positional Encoding Patterns",
        xaxis_title="position",
        yaxis_title="PE value",
        margin=dict(l=8, r=8, t=48, b=8),
        height=420,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pe, use_container_width=True)

    st.divider()

    # --- Section 4: Combined heatmap ---
    st.markdown("### Combined representation")
    fig_comb = go.Figure(
        data=go.Heatmap(
            z=combined,
            x=dim_labels,
            y=y_tick_labels,
            colorscale="Viridis",
            colorbar=dict(title="value"),
        )
    )
    fig_comb.update_layout(
        title="Embeddings After Positional Encoding",
        xaxis_title="embedding dimensions",
        yaxis_title="tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=48, b=8),
        height=max(320, 40 + seq_len * 28),
        template="plotly_white",
    )
    st.plotly_chart(fig_comb, use_container_width=True)

    st.divider()

    # --- Section 5: PCA ---
    st.markdown("### Token similarity structure (PCA)")
    if seq_len >= 2:
        pca = PCA(n_components=2, random_state=42)
        xy = pca.fit_transform(combined)
        fig_pca = go.Figure(
            data=go.Scatter(
                x=xy[:, 0],
                y=xy[:, 1],
                mode="markers+text",
                text=tokens,
                textposition="top center",
                marker=dict(size=12, color="#4c78a8"),
            )
        )
        fig_pca.update_layout(
            title="2D Token Representation Space",
            xaxis_title="PC1",
            yaxis_title="PC2",
            margin=dict(l=8, r=8, t=48, b=8),
            height=500,
            template="plotly_white",
        )
        st.plotly_chart(fig_pca, use_container_width=True)
    else:
        st.caption("Need at least two tokens to fit a 2D PCA projection.")

    st.divider()

    # --- Section 6: Educational ---
    st.info(
        "Embeddings capture token meaning, while positional encoding injects sequence order "
        "information."
    )
    st.info(
        "**Key takeaway:** Observe how tokens gain unique position-aware representations even "
        "if repeated."
    )


def render_attention_tab(config: dict[str, Any]) -> None:
    """Single-head scaled dot-product self-attention from combined embeddings."""
    _ = config
    st.subheader("Self Attention")

    X = st.session_state.get("combined_embeddings")
    tokens = list(st.session_state.get("tokens") or [])
    if X is None or len(tokens) == 0:
        st.warning(
            "Please compute combined embeddings in the Embeddings + Position tab first."
        )
        return

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        st.warning(
            "Please compute combined embeddings in the Embeddings + Position tab first."
        )
        return

    seq_len, d_model = X.shape
    if len(tokens) < seq_len:
        st.warning(
            "Tokens and embeddings are out of sync. Re-run the Text Preprocessing and "
            "Embeddings + Position tabs."
        )
        return
    tokens = tokens[:seq_len]
    token_labels_q = [f"Q {i}: {t}" for i, t in enumerate(tokens)]
    token_labels_k = [f"K {i}: {t}" for i, t in enumerate(tokens)]
    y_tick_out = [f"{i}: {t}" for i, t in enumerate(tokens)]
    dim_labels = [f"d{i}" for i in range(d_model)]

    out = single_head_self_attention(X)
    Q, K, V = out["queries"], out["keys"], out["values"]
    scores = out["attention_scores"]
    weights = out["attention_weights"]
    attn_out = out["attention_output"]

    st.session_state.queries = Q
    st.session_state.keys = K
    st.session_state.values = V
    st.session_state.attention_scores = scores
    st.session_state.attention_weights = weights
    st.session_state.attention_output = attn_out

    # --- Section 1: Q K V shapes ---
    st.markdown("### Q · K · V shapes")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Query shape", str(Q.shape))
    m2.metric("Key shape", str(K.shape))
    m3.metric("Value shape", str(V.shape))
    m4.metric("Output shape", str(attn_out.shape))

    st.divider()

    # --- Section 2: Attention weight heatmap ---
    st.markdown("### Self-attention weights")
    text_ann = np.round(weights, 2).astype(str)
    fig_w = go.Figure(
        data=go.Heatmap(
            z=weights,
            x=token_labels_k,
            y=token_labels_q,
            text=text_ann,
            texttemplate="%{text}",
            textfont={"size": 9},
            colorscale="Blues",
            colorbar=dict(title="weight"),
            zmin=0,
            zmax=1,
        )
    )
    fig_w.update_layout(
        title="Self-Attention Weight Matrix",
        xaxis_title="key tokens",
        yaxis_title="query tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=56, b=8),
        height=max(400, 48 + seq_len * 36),
        template="plotly_white",
    )
    st.plotly_chart(fig_w, use_container_width=True)

    st.divider()

    # --- Section 3: Token-to-token focus ---
    st.markdown("### Token-to-token focus")
    pick_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]
    choice = st.selectbox("Select token to inspect", options=pick_labels, index=0, key="attention_token_select")
    sel_idx = pick_labels.index(choice)
    row = weights[sel_idx, :]

    fig_bar = go.Figure(
        data=go.Bar(
            x=pick_labels,
            y=row,
            marker_color="#4c78a8",
        )
    )
    fig_bar.update_layout(
        title="How selected token attends to others",
        xaxis_title="key position / token",
        yaxis_title="attention weight",
        margin=dict(l=8, r=8, t=56, b=120),
        height=460,
        template="plotly_white",
        xaxis=dict(tickangle=-35),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # --- Section 4: Contextual output heatmap ---
    st.markdown("### Contextualized representations")
    fig_o = go.Figure(
        data=go.Heatmap(
            z=attn_out,
            x=dim_labels,
            y=y_tick_out,
            colorscale="Viridis",
            colorbar=dict(title="value"),
        )
    )
    fig_o.update_layout(
        title="Contextualized Token Representations",
        xaxis_title="embedding dimensions",
        yaxis_title="tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=56, b=8),
        height=max(360, 40 + seq_len * 28),
        template="plotly_white",
    )
    st.plotly_chart(fig_o, use_container_width=True)

    st.divider()

    # --- Section 5: Token relationship graph ---
    st.markdown("### Token relationship graph")
    threshold = 0.15
    G = nx.DiGraph()
    for i in range(seq_len):
        G.add_node(i, token=tokens[i])
    for i in range(seq_len):
        for j in range(seq_len):
            w = float(weights[i, j])
            if w > threshold:
                G.add_edge(i, j, weight=w)

    fig_g, ax_g = plt.subplots(figsize=(14, 10))
    pos = nx.spring_layout(G, k=2.2 / max(np.sqrt(seq_len), 1), iterations=100, seed=42)
    node_labels = {i: f"{tokens[i]}\n({i})" for i in range(seq_len)}
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=list(range(seq_len)),
        node_color="#6baed6",
        node_size=2200,
        edgecolors="#2171b5",
        linewidths=2,
        ax=ax_g,
    )
    edgelist = list(G.edges())
    if edgelist:
        edge_w = [G[u][v]["weight"] for u, v in edgelist]
        widths = [max(0.5, 8 * w) for w in edge_w]
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=edgelist,
            width=widths,
            edge_color="#3182bd",
            alpha=0.75,
            arrows=True,
            arrowsize=24,
            arrowstyle="-|>",
            connectionstyle="arc3,rad=0.08",
            ax=ax_g,
        )
    nx.draw_networkx_labels(
        G,
        pos,
        labels=node_labels,
        font_size=9,
        font_weight="bold",
        font_color="#08306b",
        ax=ax_g,
    )
    ax_g.set_title("Token Relationship Graph", fontsize=16, fontweight="bold", pad=12)
    ax_g.axis("off")
    ax_g.set_facecolor("#f7fbff")
    fig_g.patch.set_facecolor("#f7fbff")
    plt.tight_layout()
    st.pyplot(fig_g, use_container_width=True)
    plt.close(fig_g)

    st.divider()

    # --- Section 6: Educational ---
    st.info(
        "Each token creates queries and compares them with keys of all other tokens to decide "
        "what information to gather."
    )
    st.info(
        "**Key takeaway:** Observe which words strongly influence the meaning of the selected "
        "token."
    )


def render_multihead_tab(config: dict[str, Any]) -> None:
    """Multi-head self-attention: per-head maps, merge, and diversity."""
    st.subheader("Multi Head Attention")

    X = st.session_state.get("combined_embeddings")
    tokens = list(st.session_state.get("tokens") or [])
    if X is None or len(tokens) == 0:
        st.warning(
            "Please compute combined embeddings in the Embeddings + Position tab first."
        )
        return

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0:
        st.warning(
            "Please compute combined embeddings in the Embeddings + Position tab first."
        )
        return

    seq_len, d_model = X.shape
    if len(tokens) < seq_len:
        st.warning(
            "Tokens and embeddings are out of sync. Re-run the Text Preprocessing and "
            "Embeddings + Position tabs."
        )
        return
    tokens = tokens[:seq_len]

    num_heads = int(config.get("attention_heads", config.get("num_heads", 4)))
    if num_heads < 1:
        num_heads = 1

    if d_model % num_heads != 0:
        st.error(
            f"Embedding dimension ({d_model}) must be divisible by the number of attention "
            f"heads ({num_heads}). Adjust the embedding dimension slider to a compatible "
            "value (e.g. a multiple of the head count)."
        )
        return

    head_dim = d_model // num_heads

    mh = multi_head_self_attention(X, num_heads)
    head_weights: list[np.ndarray] = mh["head_weights"]
    head_outputs: list[np.ndarray] = mh["head_outputs"]
    concat_heads: np.ndarray = mh["concat_heads"]
    merged_output: np.ndarray = mh["merged_output"]

    st.session_state.multihead_weights = head_weights
    st.session_state.multihead_outputs = head_outputs
    st.session_state.multihead_merged_output = merged_output

    y_q = [f"Q {i}: {t}" for i, t in enumerate(tokens)]
    x_k = [f"K {i}: {t}" for i, t in enumerate(tokens)]
    y_out = [f"{i}: {t}" for i, t in enumerate(tokens)]
    dim_labels = [f"d{i}" for i in range(d_model)]
    pick_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    # --- Section 1: Head metrics ---
    st.markdown("### Head metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Number of heads", num_heads)
    c2.metric("Head dimension", head_dim)
    c3.metric("Merged output shape", str(merged_output.shape))
    c4.metric("Concatenated tensor shape", str(concat_heads.shape))

    st.divider()

    # --- Section 2: Head-wise attention maps ---
    st.markdown("### Head-wise attention maps")
    grid_cols = max(1, math.ceil(math.sqrt(num_heads)))
    grid_rows = math.ceil(num_heads / grid_cols)
    hi = 0
    for _r in range(grid_rows):
        if hi >= num_heads:
            break
        row_cols = st.columns(grid_cols)
        for c in range(grid_cols):
            if hi >= num_heads:
                break
            with row_cols[c]:
                w = head_weights[hi]
                ann = np.round(w, 2).astype(str)
                fig_h = go.Figure(
                    data=go.Heatmap(
                        z=w,
                        x=x_k,
                        y=y_q,
                        text=ann,
                        texttemplate="%{text}",
                        textfont={"size": 8},
                        colorscale="Blues",
                        zmin=0,
                        zmax=1,
                        colorbar=dict(title="w"),
                    )
                )
                fig_h.update_layout(
                    title=f"Head {hi + 1}",
                    margin=dict(l=8, r=8, t=40, b=8),
                    height=max(260, 36 + seq_len * 26),
                    template="plotly_white",
                    yaxis=dict(autorange="reversed"),
                )
                st.plotly_chart(fig_h, use_container_width=True)
            hi += 1

    st.divider()

    # --- Section 3: Head comparison for selected token ---
    st.markdown("### Head comparison for selected token")
    choice = st.selectbox("Select token to inspect", options=pick_labels, index=0, key="multihead_token_select")
    sel_idx = pick_labels.index(choice)

    fig_cmp = go.Figure()
    x_idx = np.arange(seq_len)
    for h in range(num_heads):
        fig_cmp.add_trace(
            go.Scatter(
                x=x_idx,
                y=head_weights[h][sel_idx, :],
                mode="lines+markers",
                name=f"Head {h + 1}",
            )
        )
    fig_cmp.update_layout(
        title="Attention to each key position by head (same query row)",
        xaxis_title="key index",
        yaxis_title="attention weight",
        xaxis=dict(tickmode="array", tickvals=x_idx, ticktext=pick_labels),
        margin=dict(l=8, r=8, t=48, b=8),
        height=440,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    st.divider()

    # --- Section 4: Merged output heatmap ---
    st.markdown("### Merged multi-head output")
    fig_m = go.Figure(
        data=go.Heatmap(
            z=merged_output,
            x=dim_labels,
            y=y_out,
            colorscale="Viridis",
            colorbar=dict(title="value"),
        )
    )
    fig_m.update_layout(
        title="Merged Multi-Head Representation",
        xaxis_title="embedding dimensions",
        yaxis_title="tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=56, b=8),
        height=max(360, 40 + seq_len * 28),
        template="plotly_white",
    )
    st.plotly_chart(fig_m, use_container_width=True)

    st.divider()

    # --- Section 5: Diversity ---
    st.markdown("### Head diversity")
    diversity = mean_pairwise_attention_diversity(head_weights)
    st.metric("Head Diversity Score", f"{diversity:.4f}")

    st.divider()

    # --- Section 6: Educational ---
    st.info(
        "Each attention head learns a different perspective on token relationships, allowing "
        "richer contextual understanding."
    )
    st.info(
        "**Key takeaway:** Observe how different heads focus on different words for the same "
        "selected token."
    )


def _phase6_forward_or_none() -> dict[str, np.ndarray] | None:
    """Encoder block after multi-head: residuals, layer norms, FFN; persist to session state."""
    mh = st.session_state.get("multihead_merged_output")
    ce = st.session_state.get("combined_embeddings")
    tokens = list(st.session_state.get("tokens") or [])
    if mh is None:
        st.warning(
            "Please compute multi-head merged output in the Multi Head Attention tab first."
        )
        return None
    if ce is None:
        st.warning(
            "Please compute combined embeddings in the Embeddings + Position tab first."
        )
        return None
    mh = np.asarray(mh, dtype=np.float64)
    ce = np.asarray(ce, dtype=np.float64)
    if mh.ndim != 2 or ce.ndim != 2 or mh.shape != ce.shape:
        st.warning(
            "Combined embeddings and multi-head output must have the same shape. Re-run "
            "earlier tabs."
        )
        return None
    seq_len = mh.shape[0]
    if len(tokens) < seq_len:
        st.warning(
            "Tokens are out of sync with tensors. Re-run Text Preprocessing and Embeddings."
        )
        return None

    out = forward_encoder_block(ce, mh)
    st.session_state.residual_1 = out["residual_1"]
    st.session_state.residual_norm_1 = out["residual_norm_1"]
    st.session_state.ffn_output = out["ffn_output"]
    st.session_state.residual_2 = out["residual_2"]
    st.session_state.final_encoder_output = out["final_encoder_output"]
    return out


def render_ffn_tab(config: dict[str, Any]) -> None:
    """FFN transformation and representation shift vs final encoder output."""
    _ = config
    st.subheader("Feed Forward")

    out = _phase6_forward_or_none()
    if out is None:
        return

    ffn_out = out["ffn_output"]
    ffn_hid = out["ffn_hidden"]
    rn1 = out["residual_norm_1"]
    final_enc = out["final_encoder_output"]
    seq_len, d_model = ffn_out.shape
    tokens = list(st.session_state.get("tokens") or [])[:seq_len]
    y_lbl = [f"{i}: {t}" for i, t in enumerate(tokens)]
    dim_lbl = [f"d{i}" for i in range(d_model)]

    # --- Section 1: FFN shapes ---
    st.markdown("### FFN shapes")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Input shape", str(rn1.shape))
    m2.metric("Hidden layer shape", str(ffn_hid.shape))
    m3.metric("Output shape", str(ffn_out.shape))
    m4.metric("Final block output shape", str(final_enc.shape))

    st.divider()

    # --- Section 2: FFN heatmap ---
    st.markdown("### Feed-forward transformation")
    fig_ff = go.Figure(
        data=go.Heatmap(
            z=ffn_out,
            x=dim_lbl,
            y=y_lbl,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="value"),
        )
    )
    fig_ff.update_layout(
        title="Feed Forward Token Transformation",
        xaxis_title="dimensions",
        yaxis_title="tokens",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=8, r=8, t=56, b=8),
        height=max(360, 40 + seq_len * 28),
        template="plotly_white",
    )
    st.plotly_chart(fig_ff, use_container_width=True)

    st.divider()

    # --- Section 3: PCA before vs after FFN block ---
    st.markdown("### Representation shift (PCA)")
    z_fit = np.vstack([rn1, final_enc])
    pca = PCA(n_components=2, random_state=42)
    pca.fit(z_fit)
    xy_rn = pca.transform(rn1)
    xy_fin = pca.transform(final_enc)

    fig_pca = go.Figure()
    fig_pca.add_trace(
        go.Scatter(
            x=xy_rn[:, 0],
            y=xy_rn[:, 1],
            mode="markers+text",
            text=tokens,
            textposition="top center",
            name="After 1st norm (FFN input)",
            marker=dict(symbol="circle", size=14, line=dict(width=1, color="#333"), color="#4c78a8"),
        )
    )
    fig_pca.add_trace(
        go.Scatter(
            x=xy_fin[:, 0],
            y=xy_fin[:, 1],
            mode="markers+text",
            text=tokens,
            textposition="bottom center",
            name="Final encoder output",
            marker=dict(symbol="diamond", size=16, line=dict(width=1, color="#333"), color="#f58518"),
        )
    )
    fig_pca.update_layout(
        title="Representation Shift After FFN",
        xaxis_title="PC1",
        yaxis_title="PC2",
        margin=dict(l=8, r=8, t=56, b=8),
        height=560,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pca, use_container_width=True)


def render_residual_tab(config: dict[str, Any]) -> None:
    """Residual connections and layer normalization visualization."""
    _ = config
    st.subheader("Residual + Norm")

    out = _phase6_forward_or_none()
    if out is None:
        return

    residual_1 = out["residual_1"]
    residual_norm_1 = out["residual_norm_1"]
    seq_len, d_model = residual_1.shape
    tokens = list(st.session_state.get("tokens") or [])[:seq_len]
    y_lbl = [f"{i}: {t}" for i, t in enumerate(tokens)]
    dim_lbl = [f"d{i}" for i in range(d_model)]

    # --- Section 1: Flow diagram ---
    st.markdown("### Residual connection flow")
    st.markdown(
        """
```text
  ┌──────────────────────────────────────────────────────────────────────────┐
  │  combined_embeddings  +  multihead_merged_output   ──►  residual stream   │
  └──────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │   Layer Normalization   │
                           └────────────────────────┘
                                        │
                                        ▼
                           ┌────────────────────────┐
                           │  FFN:  W₁ → ReLU → W₂  │
                           └────────────────────────┘
                                        │
                                        ▼
              norm_output  +  ffn_output  ──►  add  ──►  Layer Normalization  ──►  output
```
**Path:** Input + Multi-Head → **Norm** → **FFN** → **Add** → **Norm**
        """.strip()
    )

    st.divider()

    # --- Section 2: Norm comparison ---
    st.markdown("### Normalization comparison")
    h1, h2 = st.columns(2)
    with h1:
        st.caption("Before normalization (after first residual sum)")
        fig_b = go.Figure(
            data=go.Heatmap(
                z=residual_1,
                x=dim_lbl,
                y=y_lbl,
                colorscale="Viridis",
                colorbar=dict(title="value"),
            )
        )
        fig_b.update_layout(
            title="Before layer normalization",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=8, r=8, t=40, b=8),
            height=max(320, 36 + seq_len * 26),
            template="plotly_white",
        )
        st.plotly_chart(fig_b, use_container_width=True)
    with h2:
        st.caption("After normalization (stabilized activations)")
        fig_a = go.Figure(
            data=go.Heatmap(
                z=residual_norm_1,
                x=dim_lbl,
                y=y_lbl,
                colorscale="Viridis",
                colorbar=dict(title="value"),
            )
        )
        fig_a.update_layout(
            title="After layer normalization",
            yaxis=dict(autorange="reversed"),
            margin=dict(l=8, r=8, t=40, b=8),
            height=max(320, 36 + seq_len * 26),
            template="plotly_white",
        )
        st.plotly_chart(fig_a, use_container_width=True)

    st.divider()

    # --- Section 3: Token stability metrics ---
    st.markdown("### Token stability metrics")
    mean_b = float(np.mean(residual_1))
    mean_a = float(np.mean(residual_norm_1))
    std_b = float(np.std(residual_1))
    std_a = float(np.std(residual_norm_1))
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Mean activation (before norm)", f"{mean_b:.4f}")
    s2.metric("Mean activation (after norm)", f"{mean_a:.4f}")
    s3.metric("Std (before norm)", f"{std_b:.4f}")
    s4.metric("Std (after norm)", f"{std_a:.4f}")

    st.divider()

    # --- Section 4: Educational ---
    st.info(
        "Residual connections preserve original information while layer normalization "
        "stabilizes learning and prevents exploding activations."
    )
    st.info(
        "**Key takeaway:** Observe how normalization smooths extreme activations while "
        "residuals preserve context."
    )


def render_layer_evolution_tab(config: dict[str, Any]) -> None:
    """Stacked layer simulation, PCA animation, token journey, similarity, norms."""
    st.subheader("Layer Evolution")

    final_out = st.session_state.get("final_encoder_output")
    tokens = list(st.session_state.get("tokens") or [])
    if final_out is None:
        st.warning(
            "Please complete the encoder block (Feed Forward and Residual + Norm tabs) first."
        )
        return

    h0 = np.asarray(final_out, dtype=np.float64)
    if h0.ndim != 2 or h0.shape[0] == 0:
        st.warning(
            "Please complete the encoder block (Feed Forward and Residual + Norm tabs) first."
        )
        return

    seq_len, d_model = h0.shape
    num_layers = int(config.get("num_layers", 4))
    if num_layers < 1:
        num_layers = 1

    if len(tokens) < seq_len:
        st.warning("Tokens are out of sync with representations. Re-run preprocessing.")
        return
    tokens = tokens[:seq_len]
    pick_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    history = simulate_layer_stack(h0, num_layers)
    st.session_state.layer_outputs_history = history

    # --- Section 1: Layer metrics ---
    st.markdown("### Layer metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total layers", num_layers)
    c2.metric("Sequence length", seq_len)
    c3.metric("Embedding dimension", d_model)
    c4.metric("History tensor shape", str(history.shape))

    st.divider()

    # --- Section 2: Animated PCA across layers ---
    st.markdown("### Token representation evolution (PCA)")
    stacked = np.concatenate([history[L] for L in range(num_layers)], axis=0)
    pca_anim = PCA(n_components=2, random_state=42)
    pca_anim.fit(stacked)
    xy_layers = [pca_anim.transform(history[L]) for L in range(num_layers)]

    fig_anim = go.Figure()
    L0 = 0
    fig_anim.add_trace(
        go.Scatter(
            x=xy_layers[L0][:, 0],
            y=xy_layers[L0][:, 1],
            mode="markers+text",
            text=tokens,
            textposition="top center",
            marker=dict(size=14, line=dict(width=1, color="#333"), color="#4c78a8"),
            name="tokens",
        )
    )
    frames = []
    for L in range(num_layers):
        xy = xy_layers[L]
        frames.append(
            go.Frame(
                name=str(L),
                data=[
                    go.Scatter(
                        x=xy[:, 0],
                        y=xy[:, 1],
                        mode="markers+text",
                        text=tokens,
                        textposition="top center",
                        marker=dict(size=14, line=dict(width=1, color="#333"), color="#4c78a8"),
                    )
                ],
                layout=go.Layout(
                    title_text=(
                        f"Token Representation Evolution Across Layers — layer {L + 1} / {num_layers}"
                    ),
                ),
            )
        )
    fig_anim.frames = tuple(frames)

    fig_anim.update_layout(
        title=f"Token Representation Evolution Across Layers — layer 1 / {num_layers}",
        xaxis_title="PC1",
        yaxis_title="PC2",
        height=580,
        template="plotly_white",
        margin=dict(l=8, r=8, t=56, b=8),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=1.18,
                xanchor="left",
                yanchor="bottom",
                showactive=False,
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=450, redraw=True),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                yanchor="top",
                y=-0.12,
                xanchor="left",
                x=0.0,
                currentvalue=dict(prefix="Layer: ", visible=True),
                pad=dict(t=40),
                len=0.95,
                steps=[
                    dict(
                        args=[
                            [str(L)],
                            dict(
                                frame=dict(duration=0, redraw=True),
                                mode="immediate",
                                transition=dict(duration=0),
                            ),
                        ],
                        label=str(L + 1),
                        method="animate",
                    )
                    for L in range(num_layers)
                ],
            )
        ],
    )
    st.plotly_chart(fig_anim, use_container_width=True)

    st.divider()

    # --- Section 3: Single token journey ---
    st.markdown("### Single token journey")
    choice = st.selectbox("Track token across layers", options=pick_labels, index=0)
    tok_idx = pick_labels.index(choice)
    path = history[:, tok_idx, :]

    if num_layers == 1:
        v = path[0]
        x1 = float(v[0])
        y1 = float(v[1]) if d_model > 1 else 0.0
        xy_p = np.array([[x1, y1]])
        fig_path = go.Figure(
            go.Scatter(
                x=xy_p[:, 0],
                y=xy_p[:, 1],
                mode="markers+text",
                text=["Layer 1"],
                textposition="top center",
                marker=dict(size=18, symbol="star", color="#2ca02c"),
            )
        )
        fig_path.update_layout(
            title="Selected Token Context Journey",
            xaxis_title="dim 0",
            yaxis_title="dim 1",
            height=480,
            template="plotly_white",
            annotations=[
                dict(
                    text="Layer 1 → Layer 1",
                    xref="paper",
                    yref="paper",
                    x=0.02,
                    y=1.08,
                    showarrow=False,
                    font=dict(size=14, color="#333"),
                )
            ],
        )
    else:
        pca_path = PCA(n_components=2, random_state=42)
        xy_p = pca_path.fit_transform(path)
        layer_nums = np.arange(1, num_layers + 1)
        fig_path = go.Figure()
        fig_path.add_trace(
            go.Scatter(
                x=xy_p[:, 0],
                y=xy_p[:, 1],
                mode="lines+markers+text",
                text=[f"L{l}" for l in layer_nums],
                textposition="top center",
                line=dict(width=3, color="#393b79"),
                marker=dict(
                    size=11,
                    color=layer_nums,
                    colorscale="Plasma",
                    showscale=True,
                    colorbar=dict(title="layer"),
                ),
                name="trajectory",
            )
        )
        fig_path.add_trace(
            go.Scatter(
                x=[xy_p[0, 0]],
                y=[xy_p[0, 1]],
                mode="markers",
                marker=dict(size=18, symbol="star", color="#2ca02c"),
                name="Layer 1",
                showlegend=True,
            )
        )
        fig_path.add_trace(
            go.Scatter(
                x=[xy_p[-1, 0]],
                y=[xy_p[-1, 1]],
                mode="markers",
                marker=dict(size=18, symbol="diamond", color="#d62728"),
                name=f"Layer {num_layers}",
                showlegend=True,
            )
        )
        fig_path.update_layout(
            title="Selected Token Context Journey",
            xaxis_title="PC1",
            yaxis_title="PC2",
            height=560,
            template="plotly_white",
            annotations=[
                dict(
                    text=f"Layer 1 → Layer {num_layers}",
                    xref="paper",
                    yref="paper",
                    x=0.02,
                    y=1.05,
                    showarrow=False,
                    font=dict(size=14, color="#333"),
                )
            ],
        )
    st.plotly_chart(fig_path, use_container_width=True)

    st.divider()

    # --- Section 4: Layer similarity ---
    st.markdown("### Layer-to-layer similarity")
    sim = layer_cosine_similarity_matrix(history)
    layer_names = [f"L{l + 1}" for l in range(num_layers)]
    fig_sim = go.Figure(
        data=go.Heatmap(
            z=sim,
            x=layer_names,
            y=layer_names,
            colorscale="YlOrRd",
            zmin=0,
            zmax=1,
            colorbar=dict(title="cosine"),
        )
    )
    fig_sim.update_layout(
        title="Layer-to-Layer Similarity",
        margin=dict(l=8, r=8, t=56, b=8),
        height=max(400, num_layers * 36 + 120),
        template="plotly_white",
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_sim, use_container_width=True)

    st.divider()

    # --- Section 5: Stabilization ---
    st.markdown("### Representation stability")
    norms_l = mean_token_norm_per_layer(history)
    fig_n = go.Figure(
        go.Scatter(
            x=list(range(1, num_layers + 1)),
            y=norms_l,
            mode="lines+markers",
            marker=dict(size=10),
            line=dict(width=2, color="#2ca02c"),
        )
    )
    fig_n.update_layout(
        title="Representation Stabilization Across Depth",
        xaxis_title="layer",
        yaxis_title="mean ‖token vector‖₂",
        margin=dict(l=8, r=8, t=56, b=8),
        height=420,
        template="plotly_white",
        xaxis=dict(dtick=1),
    )
    st.plotly_chart(fig_n, use_container_width=True)

    st.divider()

    # --- Section 6: Educational ---
    st.info(
        "Each transformer layer refines token meaning by repeatedly mixing context and "
        "transforming representations."
    )
    st.info(
        "**Key takeaway:** Observe how early layers move rapidly while deeper layers stabilize "
        "into contextual meaning."
    )


def render_explainability_tab() -> None:
    st.subheader("Explainability Playground")
    
    tokens = st.session_state.get("tokens")
    attention_weights = st.session_state.get("attention_weights")
    multihead_weights = st.session_state.get("multihead_weights")
    layer_outputs_history = st.session_state.get("layer_outputs_history")
    final_output = st.session_state.get("final_encoder_output")

    if tokens is None or attention_weights is None or layer_outputs_history is None or final_output is None:
        st.warning("Data missing. Please run through the earlier tabs to generate tokens, attention weights, and layer outputs.")
        return

    st.success("Transformer pipeline fully simulated successfully!")
    if "balloons_shown" not in st.session_state:
        st.balloons()
        st.session_state.balloons_shown = True

    # --- Section 1: Token Importance Ranking ---
    st.markdown("### Most Influential Tokens")
    importance_df = compute_token_importance(tokens, attention_weights)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(importance_df, use_container_width=True, hide_index=True)
    with col2:
        top_token = importance_df.iloc[0]["token"]
        top_score = importance_df.iloc[0]["importance_score"]
        st.metric("Top Token", top_token, f"{top_score:.3f} importance")
        
        fig1 = go.Figure(go.Bar(
            x=importance_df["importance_score"],
            y=importance_df["token"],
            orientation='h',
            marker_color='#4c78a8'
        ))
        fig1.update_layout(title="Token Importance Score", template="plotly_white", margin=dict(l=0, r=0, t=30, b=0), yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig1, use_container_width=True)
    st.divider()

    # --- Section 2: Strongest Token Relationships ---
    st.markdown("### Strongest Token Relationships")
    relations_df = compute_strongest_relationships(tokens, attention_weights)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(relations_df[["source", "target", "weight"]], use_container_width=True, hide_index=True)
    with col2:
        if not relations_df.empty:
            G = nx.DiGraph()
            seq_len = len(tokens)
            for i in range(seq_len):
                G.add_node(i, label=tokens[i])
            for _, row in relations_df.iterrows():
                G.add_edge(row["source_idx"], row["target_idx"], weight=row["weight"])
            
            fig_g, ax_g = plt.subplots(figsize=(6, 4))
            pos = nx.spring_layout(G, seed=42)
            nx.draw_networkx_nodes(G, pos, node_color="#6baed6", node_size=1000, edgecolors="#2171b5", ax=ax_g)
            edgelist = list(G.edges())
            edge_w = [G[u][v]["weight"] * 5 for u, v in edgelist]
            nx.draw_networkx_edges(G, pos, edgelist=edgelist, width=edge_w, edge_color="#3182bd", alpha=0.7, arrows=True, arrowsize=15, connectionstyle="arc3,rad=0.1", ax=ax_g)
            labels = {i: tokens[i] for i in G.nodes()}
            nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, ax=ax_g)
            ax_g.axis("off")
            st.pyplot(fig_g, use_container_width=True)
            plt.close(fig_g)
    st.divider()

    # --- Section 3: Attention Concentration ---
    st.markdown("### Attention Concentration by Token")
    entropy_df = compute_attention_entropy(tokens, attention_weights)
    
    col1, col2 = st.columns([1, 2])
    with col1:
        st.dataframe(entropy_df, use_container_width=True, hide_index=True)
        focused_token = entropy_df.loc[entropy_df["entropy"].idxmin()]["token"]
        st.metric("Most Focused Token (Lowest Entropy)", focused_token)
    with col2:
        fig3 = go.Figure(go.Bar(x=entropy_df["token"], y=entropy_df["entropy"], marker_color='#f58518'))
        fig3.update_layout(title="Entropy of Attention (Lower = Focused, Higher = Broad)", template="plotly_white", margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig3, use_container_width=True)
    st.divider()

    # --- Section 4: Contextual Meaning Shift ---
    st.markdown("### Contextual Meaning Shift")
    st.caption("Enter two sentences with a shared word to see how its representation shifts due to context.")
    s_a = st.text_input("Sentence A", "The bank of the river.")
    s_b = st.text_input("Sentence B", "I need to deposit money in the bank.")
    
    if s_a and s_b:
        clean_a = clean_text(s_a)
        clean_b = clean_text(s_b)
        tok_a = tokenize(clean_a, TokenizationMode("Word"))
        tok_b = tokenize(clean_b, TokenizationMode("Word"))
        shared = set(tok_a).intersection(set(tok_b))
        
        st.write(f"**Shared tokens:** {', '.join(shared) if shared else 'None'}")
        
        st.info("In Transformers, tokens do not have a static representation. The token's embedding is updated layer-by-layer based on attention to other tokens in the sequence. Even if the same word appears, its final representation is entirely context-dependent.")
    st.divider()

    # --- Section 5: Layer Influence Explorer ---
    st.markdown("### Selected Layer Representation")
    num_layers = len(layer_outputs_history)
    layer_idx = st.slider("Select Layer", min_value=1, max_value=num_layers, value=num_layers)
    selected_layer = layer_outputs_history[layer_idx - 1]
    
    dim_labels = [f"d{i}" for i in range(selected_layer.shape[1])]
    tok_labels = [f"{i}: {t}" for i, t in enumerate(tokens[:selected_layer.shape[0]])]
    
    fig_layer = go.Figure(data=go.Heatmap(z=selected_layer, x=dim_labels, y=tok_labels, colorscale="Viridis"))
    fig_layer.update_layout(title=f"Layer {layer_idx} Representations", template="plotly_white", height=300, yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig_layer, use_container_width=True)
    
    final_rep = final_output
    # Compute row-wise cosine similarity to final representation
    norm_sel = np.linalg.norm(selected_layer, axis=1, keepdims=True)
    norm_final = np.linalg.norm(final_rep, axis=1, keepdims=True)
    cos_sim = np.sum(selected_layer * final_rep, axis=1, keepdims=True) / (norm_sel * norm_final + 1e-9)
    
    sim_df = pd.DataFrame({"token": tokens[:selected_layer.shape[0]], "cos_sim_to_final": cos_sim.flatten()})
    st.write(f"Cosine Similarity of Layer {layer_idx} tokens to Final Output:")
    st.dataframe(sim_df.T, use_container_width=True)
    st.divider()

    # --- Section 6: Export Insights ---
    st.markdown("### Export Insights")
    csv_data = export_insights_csv(importance_df, relations_df, entropy_df)
    st.download_button("Download Explainability Report CSV", data=csv_data, file_name="transformer_explainability_report.csv", mime="text/csv")
    
    st.success("You can now inspect how transformers build meaning, distribute focus, and refine token representations across layers.\n\n**Use this playground to understand why transformers are powerful for language understanding.**")
