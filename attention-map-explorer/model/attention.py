from transformers import AutoTokenizer, AutoModel
import torch

MODEL_NAME = "ehsanaghaei/SecureBERT"

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME, output_attentions=True)
        _model.eval()


def get_attention(text: str, layer: int, head: int):
    """
    Returns (tokens, attention_matrix) where attention_matrix is shape (seq_len, seq_len)
    for the given layer and head.
    """
    _load()
    inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = _model(**inputs)

    # outputs.attentions: tuple of (num_layers,) each shape (batch, heads, seq, seq)
    attn = outputs.attentions[layer][0, head].numpy()  # (seq_len, seq_len)

    tokens = _tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return tokens, attn
