# 🔍 Attention Map Explorer — SecBERT

> Visualize what transformer attention heads focus on inside **SecBERT**, a BERT model fine-tuned on cybersecurity corpora.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Transformers](https://img.shields.io/badge/🤗-transformers-orange)
![Gradio](https://img.shields.io/badge/gradio-4.x-green)
![Model](https://img.shields.io/badge/model-jackaduma%2FSecBERT-purple)

---

## What this does

Most people use transformer models as black boxes. This tool opens the lid.

Paste any CVE description or threat intelligence text and the app shows you **exactly which tokens each attention head is focusing on**, layer by layer. You get:

- Single-head heatmaps (inspect one head at a time)
- Mean-pooled view across all 12 heads in a layer
- Full head grid — all 12 heads for a layer at once
- 5 real CVE samples built in

SecBERT was trained specifically on cybersecurity text — so unlike vanilla BERT, it actually understands terms like `buffer overflow`, `SSRF`, `RCE`, and `CVE`. The attention patterns it produces on threat intel text are genuinely meaningful.

---

## Demo

```
Input:  "A buffer overflow in OpenSSL allows remote attackers to execute
         arbitrary code via a crafted TLS handshake packet."

Layer 8, Head 3 → strong attention from "execute" → "arbitrary code"
Layer 11, Head 7 → "attackers" tightly attends to "remote" and "crafted"
```

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/attention-map-explorer
cd attention-map-explorer

# Using uv (recommended)
uv pip install -r requirements.txt

# Or pip
pip install -r requirements.txt
```

The first run will download `jackaduma/SecBERT` (~440MB) from HuggingFace and cache it locally.

---

## Run

```bash
python app.py
```

Opens at `http://127.0.0.1:7860`

---

## How to read the heatmaps

Each cell at row **i**, column **j** shows how strongly token *i* (the **query**) attends to token *j* (the **key**). Brighter = higher attention weight.

| Layer range | What you typically see |
|-------------|------------------------|
| 1–4  (early) | Syntactic patterns — punctuation, adjacent tokens, subword continuations |
| 5–8  (mid)   | Entity-level focus — attackers, CVE IDs, software names grouping together |
| 9–12 (late)  | Semantic relationships — attack vectors binding to their targets |

---

## Project structure

```
attention-map-explorer/
├── app.py              # Gradio UI entry point
├── model/
│   └── attention.py   # SecBERT loading + attention extraction
├── viz/
│   └── heatmap.py     # attention matrix → matplotlib figure
├── data/
│   └── samples.py     # 10 built-in CVE samples
└── requirements.txt
```

---

## Extending this

Ideas if you want to go further:

- **Token importance scoring** — sum attention received by each token across all heads to rank the "most attended" tokens
- **Head specialization analysis** — automatically classify each head as syntactic, semantic, or positional by its pattern
- **Cross-sentence comparison** — side-by-side heatmaps of two different CVEs to see how context shifts attention
- **Export to JSON** — save raw attention matrices for downstream analysis

---

## Model credit

**SecBERT** by [@jackaduma](https://huggingface.co/jackaduma/SecBERT) — BERT-base trained on cybersecurity text including CVE descriptions, security papers, and threat reports.

---

## License

MIT
