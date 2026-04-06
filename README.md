# 🧠 Transformer Learning Studio
Interactive Streamlit platform to visualize tokenization, embeddings, self-attention, multi-head reasoning, layer evolution, and transformer explainability.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)

## Project Overview

Transformer Learning Studio is an interactive educational playground designed to demystify how Transformers build meaning. It visualizes the step-by-step evolution of tokens from raw text into context-aware representations across multiple layers.

## Feature Highlights

- **Text Preprocessing**: Try word, subword, or character tokenization and observe vocabulary scaling.
- **Embeddings + Position**: Visualize the combination of token embeddings with sinusoidal positional encoding via heatmaps and PCA projections.
- **Self-Attention**: See how every token computes relationships with its peers through queries, keys, values, and interaction matrices.
- **Multi-Head Reasoning**: Compare different attention patterns independently by multiple heads, demonstrating how varying contextual information is gathered.
- **Layer Evolution**: Track tokens across layer depths and measure the drift of representations over time.
- **Explainability Playground**: Identify the most important tokens, visualize network relationships, identify attention concentration, and export statistical reports automatically.

## Architecture Flow

Raw Text → Clean & Tokenize → Add Position Embeddings → Attention Layers (multi-head + residual) → Feed Forward Blocks → Representation Readout → Insight Generation

## Screenshots

*(Placeholders for future screenshots)*
- `assets/screenshots/demo.gif`
- `assets/screenshots/attention.png`

## Installation

```bash
git clone https://github.com/username/transformer-learning-studio.git
cd transformer-learning-studio
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to run locally

```bash
streamlit run app.py
```

## Deployment Instructions

### HuggingFace Spaces
1. Create a New Space (Streamlit).
2. Upload this repository.
3. Automatically uses `requirements.txt` and `packages.txt`.

### Streamlit Community Cloud
1. Connect via GitHub.
2. Select `app.py` as entry point.

## Future Improvements

- Support importing custom pre-trained tiny weights from PyTorch.
- Integrate custom layer visualization components.
- Advanced projection techniques (t-SNE/UMAP natively).

## Authors

- Created by **[Placeholder Author Name]**
