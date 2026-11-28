"""Bi-encoder: transformer + mean pooling + L2 normalization (shared for queries and items)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_tokenizer(name_or_path):
    # sentencepiece models (e.g. DeBERTa-v3) can fail fast-tokenizer conversion
    try:
        return AutoTokenizer.from_pretrained(name_or_path)
    except (ValueError, OSError) as e:
        print(f"fast tokenizer failed ({type(e).__name__}), using the slow one", flush=True)
        return AutoTokenizer.from_pretrained(name_or_path, use_fast=False)


def mean_pool(last_hidden, mask):
    m = mask.unsqueeze(-1).to(last_hidden.dtype)
    return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)


class BiEncoder(nn.Module):
    def __init__(self, name_or_path, n_categories=0):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.bert = AutoModel.from_pretrained(name_or_path)
        hid = self.bert.config.hidden_size
        self.cls_head = nn.Linear(hid, n_categories) if n_categories else None

    def tokenize(self, texts, max_len):
        return self.tok(texts, padding=True, truncation=True, max_length=max_len,
                        return_tensors="pt")

    def forward(self, batch, return_raw=False):
        out = self.bert(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        raw = mean_pool(out.last_hidden_state, batch["attention_mask"])
        emb = F.normalize(raw, dim=-1)
        return (emb, raw) if return_raw else emb

    def save(self, path):
        self.bert.save_pretrained(path)
        self.tok.save_pretrained(path)
        if self.cls_head is not None:
            torch.save(self.cls_head.state_dict(), f"{path}/cls_head.pt")


@torch.no_grad()
def encode_texts(model: BiEncoder, texts, max_len, batch_size=128, device=None, desc=""):
    from tqdm import tqdm
    device = device or get_device()
    model.eval().to(device)
    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), model.bert.config.hidden_size), dtype=np.float32)
    use_amp = device == "cuda"
    for s in tqdm(range(0, len(texts), batch_size), desc=desc or "encode", leave=False):
        ids = order[s:s + batch_size]
        b = model.tokenize([texts[i] for i in ids], max_len)
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            e = model(b)
        out[ids] = e.float().cpu().numpy()
    return out
