"""Phase 4c - BiLSTM baseline (deep-learning reference point from the literature review).

Embeddings are trained from scratch (no 800 MB GloVe download) with max-pooled BiLSTM states.
    python scripts/train_lstm.py --epochs 3
"""

from __future__ import annotations

import argparse
import collections
import logging
import re
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from verilens.config import MODELS_DIR, PROCESSED_DIR, SEED, device
from verilens.models.evaluate import compute_metrics, load_split, per_group_metrics, update_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("lstm")
TOKEN = re.compile(r"[a-z0-9']+|[!?]")


def tokenize(t: str) -> list[str]:
    return TOKEN.findall(t.lower())[:400]


class BiLSTM(nn.Module):
    def __init__(self, vocab: int, emb: int = 128, hidden: int = 128):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.out = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1)
        h, _ = self.lstm(self.emb(x))
        h = h.masked_fill(~mask, -1e4).max(1).values
        return self.out(self.drop(h))


def encode(texts, vocab, max_len):
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)][:max_len]
        arr[i, : len(ids)] = ids
    return torch.from_numpy(arr)


def main(a):
    torch.manual_seed(SEED)
    dev = device()
    train, val, test, hold = (load_split(s) for s in ("train", "val", "test", "holdout"))
    counts = collections.Counter(w for t in train["full_text"] for w in tokenize(t))
    vocab = {w: i + 2 for i, (w, _) in enumerate(counts.most_common(a.vocab - 2))}
    Xtr, ytr = encode(train["full_text"], vocab, a.max_len), torch.tensor(train["label"].values)
    model = BiLSTM(len(vocab) + 2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    def predict(df):
        model.eval()
        X = encode(df["full_text"], vocab, a.max_len)
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 512):
                out.append(torch.softmax(model(X[i : i + 512].to(dev)), -1)[:, 1].cpu().numpy())
        model.train()
        return np.concatenate(out)

    t0, best, hist = time.time(), -1, []
    for ep in range(a.epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), a.bs):
            idx = perm[i : i + a.bs]
            loss = lossf(model(Xtr[idx].to(dev)), ytr[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        m = compute_metrics(val["label"], predict(val))
        probe = train.sample(3000, random_state=SEED)
        tr_acc = float(((predict(probe) >= 0.5).astype(int) == probe["label"].values).mean())
        hist.append({"epoch": ep, "train_accuracy": tr_acc, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                     "gap": tr_acc - m["accuracy"]})
        log.info("epoch %d val %s (%.0fs)", ep, hist[-1], time.time() - t0)
        if m["f1_macro"] <= best:
            log.info("early stopping: validation F1 stopped improving")
            break
        if m["f1_macro"] > best:
            best = m["f1_macro"]
            (MODELS_DIR / "lstm").mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "vocab": vocab, "max_len": a.max_len}, MODELS_DIR / "lstm" / "bilstm.pt")

    ck = torch.load(MODELS_DIR / "lstm" / "bilstm.pt", weights_only=False)
    model.load_state_dict(ck["state"])
    res = {"history": hist, "train_minutes": round((time.time() - t0) / 60, 1)}
    for split, d in (("val", val), ("test", test), ("holdout", hold)):
        p = predict(d)
        if split == "test":
            res["test"] = compute_metrics(d["label"], p)
            res["test_by_source"] = per_group_metrics(d, p)
        if split == "holdout" and len(d):
            res["holdout_by_source"] = per_group_metrics(d, p)
        pd.DataFrame({"id": d["id"].values, "p_bilstm": p}).to_parquet(PROCESSED_DIR / f"preds_lstm_{split}.parquet", index=False)
    update_metrics("bilstm", res)
    log.info("test %s", {k: round(v, 4) for k, v in res["test"].items() if isinstance(v, float)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max-len", dest="max_len", type=int, default=300)
    ap.add_argument("--vocab", type=int, default=60000)
    main(ap.parse_args())
