# Attention Map Explorer

Interactive attention visualization for **SecureBERT** — a BERT model fine-tuned on cybersecurity text.

Feed it CVE descriptions and watch which tokens the model attends to, layer by layer, head by head.

## Why this matters

Most ML projects show "I called an API." This one shows what's happening *inside* the model — token-level attention patterns across 12 layers × 12 heads of a security-domain transformer.

## Demo

![attention heatmap](assets/demo.gif)

## Quickstart

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://localhost:7860` in your browser.

## Usage

1. Paste any security text or pick one of the 10 built-in CVE samples from the dropdown.
2. Drag the **Layer** slider (0–11) and **Head** slider (0–11) to explore different attention patterns.
3. Click **Visualize** — the heatmap renders immediately.

## Project structure

```
attention-map-explorer/
├── app.py              # Gradio UI
├── model/
│   └── attention.py    # SecureBERT loading + attention extraction
├── data/
│   └── samples.py      # 10 CVE sample sentences
├── viz/
│   └── heatmap.py      # attention matrix → matplotlib figure
└── requirements.txt
```

## Model

Uses [`ehsanaghaei/SecureBERT`](https://huggingface.co/ehsanaghaei/SecureBERT) — a RoBERTa-based model pre-trained on a large cybersecurity corpus. Downloaded automatically on first run via Hugging Face Hub.

## What to look for

- **Early layers (0–3):** mostly syntactic attention — punctuation, adjacent tokens.
- **Middle layers (4–8):** entity-level patterns — CVE IDs, software names, verbs cluster together.
- **Late layers (9–11):** task-relevant semantics — vulnerability type, affected component, impact.
