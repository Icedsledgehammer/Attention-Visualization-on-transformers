import gradio as gr
from model.attention import get_attention
from viz.heatmap import make_heatmap
from data.samples import CVE_SAMPLES

NUM_LAYERS = 12  # SecureBERT has 12 transformer layers
NUM_HEADS = 12   # and 12 attention heads per layer


def run(text: str, layer: int, head: int):
    if not text.strip():
        return None, "Please enter some text."
    tokens, attn = get_attention(text, layer=layer, head=head)
    fig = make_heatmap(tokens, attn)
    info = f"Layer {layer} · Head {head} · {len(tokens)} tokens"
    return fig, info


with gr.Blocks(title="Attention Map Explorer — SecureBERT") as demo:
    gr.Markdown("## Attention Map Explorer\nVisualize what **SecureBERT** attends to inside CVE descriptions.")

    with gr.Row():
        with gr.Column(scale=1):
            text_input = gr.Textbox(
                label="Input text",
                lines=4,
                placeholder="Paste a CVE description or type your own security text…",
            )
            sample_dd = gr.Dropdown(
                choices=CVE_SAMPLES,
                label="Or pick a CVE sample",
                interactive=True,
            )
            layer_slider = gr.Slider(0, NUM_LAYERS - 1, value=11, step=1, label="Layer")
            head_slider = gr.Slider(0, NUM_HEADS - 1, value=0, step=1, label="Head")
            run_btn = gr.Button("Visualize", variant="primary")

        with gr.Column(scale=2):
            plot_out = gr.Plot(label="Attention heatmap")
            info_out = gr.Textbox(label="Info", interactive=False)

    sample_dd.change(fn=lambda s: s, inputs=sample_dd, outputs=text_input)
    run_btn.click(fn=run, inputs=[text_input, layer_slider, head_slider], outputs=[plot_out, info_out])

if __name__ == "__main__":
    demo.launch()
