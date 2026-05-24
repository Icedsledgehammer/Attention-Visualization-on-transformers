import gradio as gr
import numpy as np

from model.attention import get_attention, extract_matrix, extract_mean_matrix, num_layers, num_heads
from viz.heatmap import render_heatmap, render_head_grid
from data.samples import SAMPLES

# ── State cache ──────────────────────────────────────────────────────────────
_cache: dict = {}


def _run_model(text: str):
    """Run SecBERT on text and cache the result."""
    if text not in _cache:
        tokens, attentions = get_attention(text)
        _cache[text] = (tokens, attentions)
    return _cache[text]


# ── Core update function ──────────────────────────────────────────────────────
def update_viz(text, layer, head_mode, head_idx, colormap):
    if not text.strip():
        return None, "Enter a CVE description above."

    try:
        tokens, attentions = _run_model(text.strip())
    except Exception as e:
        return None, f"Model error: {e}"

    n_layers = num_layers(attentions)
    n_h = num_heads(attentions)

    layer = max(0, min(int(layer) - 1, n_layers - 1))   # UI is 1-indexed

    if head_mode == "All heads (grid)":
        fig = render_head_grid(attentions, layer, tokens, colormap)
        info = (
            f"**Model:** jackaduma/SecBERT  |  "
            f"**Tokens:** {len(tokens)}  |  "
            f"**Layer:** {layer + 1}/{n_layers}  |  "
            f"**Showing:** all {n_h} heads"
        )
    elif head_mode == "Mean (all heads averaged)":
        matrix = extract_mean_matrix(attentions, layer)
        fig = render_heatmap(
            matrix, tokens,
            title=f"Layer {layer + 1} — mean across {n_h} heads",
            colormap=colormap,
        )
        info = (
            f"**Model:** jackaduma/SecBERT  |  "
            f"**Tokens:** {len(tokens)}  |  "
            f"**Layer:** {layer + 1}/{n_layers}  |  "
            f"**Mode:** mean-pooled"
        )
    else:  # single head
        head_idx = max(1, min(int(head_idx), n_h))
        matrix = extract_matrix(attentions, layer, head_idx - 1)
        fig = render_heatmap(
            matrix, tokens,
            title=f"Layer {layer + 1} · Head {head_idx}",
            colormap=colormap,
        )
        info = (
            f"**Model:** jackaduma/SecBERT  |  "
            f"**Tokens:** {len(tokens)}  |  "
            f"**Layer:** {layer + 1}/{n_layers}  |  "
            f"**Head:** {head_idx}/{n_h}"
        )

    return fig, info


def load_sample(sample_text):
    return sample_text


# ── UI ────────────────────────────────────────────────────────────────────────
CSS = """
body { background: #0d1117 !important; }
.gradio-container { background: #0d1117 !important; color: #e6edf3 !important; font-family: 'JetBrains Mono', monospace; }
.gr-panel, .gr-box { background: #161b22 !important; border: 1px solid #30363d !important; }
h1 { color: #58a6ff !important; letter-spacing: -0.5px; }
.gr-button-primary { background: #238636 !important; border-color: #2ea043 !important; }
.gr-button-secondary { background: #21262d !important; border-color: #30363d !important; color: #c9d1d9 !important; }
label { color: #8b949e !important; font-size: 12px !important; }
textarea, input { background: #0d1117 !important; color: #e6edf3 !important; border: 1px solid #30363d !important; }
.gr-markdown p { color: #8b949e; font-size: 13px; }
"""

with gr.Blocks(css=CSS, title="Attention Map Explorer · SecBERT") as demo:

    gr.Markdown(
        """
# 🔍 Attention Map Explorer
### SecBERT — Cybersecurity Threat Intelligence
Visualize what transformer attention heads focus on inside **jackaduma/SecBERT**,
a BERT model fine-tuned on cybersecurity corpora.
Paste any CVE description, select a layer and head, and inspect the attention weights.
        """
    )

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="CVE / Threat Description",
                placeholder="Paste a CVE description or click a sample below…",
                lines=4,
            )

            gr.Markdown("**Quick samples**")
            sample_btns = []
            for i, s in enumerate(SAMPLES[:5]):
                btn = gr.Button(f"Sample {i + 1}: {s[:60]}…", size="sm")
                sample_btns.append((btn, s))

        with gr.Column(scale=1):
            layer_slider = gr.Slider(
                minimum=1, maximum=12, step=1, value=6,
                label="Layer  (SecBERT has 12)",
            )
            head_mode = gr.Radio(
                choices=["Single head", "Mean (all heads averaged)", "All heads (grid)"],
                value="Single head",
                label="Head mode",
            )
            head_slider = gr.Slider(
                minimum=1, maximum=12, step=1, value=1,
                label="Head index  (1–12)",
            )
            colormap = gr.Dropdown(
                choices=["viridis", "plasma", "magma", "inferno", "cividis", "Blues", "Greens"],
                value="viridis",
                label="Colormap",
            )
            run_btn = gr.Button("▶  Visualize", variant="primary")

    info_md = gr.Markdown("")
    plot_out = gr.Plot(label="Attention Heatmap")

    # ── Wire up samples ──
    for btn, sample_text in sample_btns:
        btn.click(fn=lambda s=sample_text: s, outputs=text_input)

    # ── Wire up main button ──
    run_btn.click(
        fn=update_viz,
        inputs=[text_input, layer_slider, head_mode, head_slider, colormap],
        outputs=[plot_out, info_md],
    )

    # ── Auto-update on text change (debounced by Gradio) ──
    text_input.submit(
        fn=update_viz,
        inputs=[text_input, layer_slider, head_mode, head_slider, colormap],
        outputs=[plot_out, info_md],
    )

    gr.Markdown(
        """
---
**How to read the heatmap**
Each cell (row i, col j) shows how strongly token *i* (query) attends to token *j* (key).
Brighter = higher attention weight.
Early layers often capture syntactic patterns; later layers tend to encode semantic relationships.
        """
    )

if __name__ == "__main__":
    demo.launch(share=False)
