import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_heatmap(tokens: list[str], attn_matrix: np.ndarray) -> plt.Figure:
    """Renders a square attention heatmap from tokens and a (seq_len x seq_len) matrix."""
    n = len(tokens)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.55), max(5, n * 0.5)))

    im = ax.imshow(attn_matrix, cmap="Blues", aspect="auto", vmin=0, vmax=attn_matrix.max())

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(tokens, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(tokens, fontsize=9)

    ax.set_xlabel("Key (attended to)", fontsize=10)
    ax.set_ylabel("Query (attending from)", fontsize=10)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig
