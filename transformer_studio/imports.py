"""
Centralized third-party imports for Transformer Learning Studio.

Phase 1 loads these modules so dependencies are verified and ready for
later phases (visualizations, PCA projections, graphs, etc.).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import streamlit as st

__all__ = [
    "PCA",
    "go",
    "nx",
    "np",
    "pd",
    "plt",
    "st",
]
