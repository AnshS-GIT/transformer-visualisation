import numpy as np
import pandas as pd
import math

def compute_token_importance(tokens, attention_weights):
    """Compute token importance based on mean incoming and outgoing attention."""
    seq_len = len(tokens)
    importance = []
    for i in range(seq_len):
        incoming = np.mean(attention_weights[:, i])
        outgoing = np.mean(attention_weights[i, :])
        score = (incoming + outgoing) / 2.0
        importance.append({"token": tokens[i], "importance_score": score})
    
    df = pd.DataFrame(importance)
    df = df.sort_values(by="importance_score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df

def compute_strongest_relationships(tokens, attention_weights, top_k=10):
    """Find the top_k strongest attention pairs."""
    seq_len = len(tokens)
    edges = []
    for i in range(seq_len):
        for j in range(seq_len):
            if i != j:
                edges.append({
                    "source": tokens[i],
                    "target": tokens[j],
                    "source_idx": i,
                    "target_idx": j,
                    "weight": attention_weights[i, j]
                })
    
    df = pd.DataFrame(edges)
    if not df.empty:
        df = df.sort_values(by="weight", ascending=False).head(top_k).reset_index(drop=True)
    return df

def compute_attention_entropy(tokens, attention_weights):
    """Compute entropy of attention distribution for each token."""
    seq_len = len(tokens)
    entropies = []
    for i in range(seq_len):
        row = attention_weights[i, :]
        # Add small epsilon to avoid log(0)
        entropy = -np.sum(row * np.log(row + 1e-12))
        entropies.append({"token": tokens[i], "entropy": entropy})
    
    df = pd.DataFrame(entropies)
    return df

def export_insights_csv(importance_df, relations_df, entropy_df):
    """Combine dataframes into a single CSV string for download."""
    csv_str = "--- Token Importance ---\n"
    csv_str += importance_df.to_csv(index=False)
    csv_str += "\n--- Strongest Relationships ---\n"
    if not relations_df.empty:
        csv_str += relations_df.to_csv(index=False)
    csv_str += "\n--- Attention Entropy ---\n"
    csv_str += entropy_df.to_csv(index=False)
    return csv_str.encode('utf-8')
