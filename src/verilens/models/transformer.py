"""Fine-tuned transformer classifier (default: DistilRoBERTa) with head+tail truncation and
gradient x input token attributions for explanations."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from verilens.config import MODELS_DIR, device, gpu_exclusive

log = logging.getLogger(__name__)
DEFAULT_DIR = MODELS_DIR / "transformer"


def head_tail_ids(tok, texts: list[str], max_len: int = 256, head_frac: float = 0.75) -> dict:
    """Tokenise keeping the beginning (headline + lead) and the end of long articles."""
    import torch

    enc = tok(texts, add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
    body = max_len - 2
    head = int(body * head_frac)
    ids_list = []
    for ids in enc:
        if len(ids) > body:
            ids = ids[:head] + ids[-(body - head):]
        ids_list.append([tok.cls_token_id] + ids + [tok.sep_token_id])
    width = max(len(i) for i in ids_list)
    input_ids = torch.full((len(ids_list), width), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    for i, ids in enumerate(ids_list):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attn[i, : len(ids)] = 1
    return {"input_ids": input_ids, "attention_mask": attn}


class TransformerClassifier:
    """Label convention: index 1 = real. predict_proba returns P(real)."""

    def __init__(self, model_dir: Path = DEFAULT_DIR, max_len: int = 256):
        self.model_dir = Path(model_dir)
        self.max_len = max_len
        self._model = None
        self._tok = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    self._tok = AutoTokenizer.from_pretrained(self.model_dir)
                    self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).to(device()).eval()
        return self._tok, self._model

    @property
    def available(self) -> bool:
        return (self.model_dir / "config.json").exists()


    @gpu_exclusive
    def predict_proba(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        import torch

        tok, model = self._load()
        out = []
        for i in range(0, len(texts), batch_size):
            batch = head_tail_ids(tok, texts[i : i + batch_size], self.max_len)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            with torch.no_grad():
                logits = model(**batch).logits.float()
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])


    @gpu_exclusive
    def explain(self, text: str, top_k: int = 10) -> dict:
        """Gradient x input saliency on the 'fake' logit; merges word pieces back into words."""

        tok, model = self._load()
        batch = {k: v.to(model.device) for k, v in head_tail_ids(tok, [text], self.max_len).items()}
        emb_layer = model.get_input_embeddings()
        embeds = emb_layer(batch["input_ids"]).detach().requires_grad_(True)
        logits = model(inputs_embeds=embeds, attention_mask=batch["attention_mask"]).logits
        (logits[0, 0] - logits[0, 1]).backward()  # direction of "fake"
        sal = (embeds.grad * embeds).sum(-1)[0].detach().cpu().numpy()
        toks = tok.convert_ids_to_tokens(batch["input_ids"][0].cpu())
        words, scores = [], []
        for t, s in zip(toks, sal, strict=True):
            if t in tok.all_special_tokens:
                continue
            piece = t.replace("Ġ", " ").replace("▁", " ")
            if piece.startswith(" ") or not words:
                words.append(piece.strip())
                scores.append(float(s))
            else:
                words[-1] += piece
                scores[-1] += float(s)
        agg: dict[str, float] = {}
        for w, s in zip(words, scores, strict=True):
            wl = w.lower().strip(".,!?;:\"'()[]")
            if len(wl) > 2:
                agg[wl] = agg.get(wl, 0.0) + s
        ranked = sorted(agg.items(), key=lambda kv: kv[1])
        return {
            "toward_fake": [(w, s) for w, s in ranked[::-1][:top_k] if s > 0],
            "toward_real": [(w, -s) for w, s in ranked[:top_k] if s < 0],
        }
