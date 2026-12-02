"""Phase 4b - fine-tune a transformer on the unified corpus (Apple MPS / CUDA / CPU).

    python scripts/train_transformer.py --model distilroberta-base --max-train 60000 --epochs 2
"""

from __future__ import annotations

import argparse
import logging
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from verilens.config import MODELS_DIR, PROCESSED_DIR, SEED, device
from verilens.models.evaluate import compute_metrics, load_split, per_group_metrics, update_metrics
from verilens.models.transformer import TransformerClassifier, head_tail_ids

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("transformer")


def stratified_cap(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Subsample to n rows keeping every (source, label) cell, capping big cells first."""
    if n <= 0 or len(df) <= n:
        return df
    frac = n / len(df)
    parts = [g.sample(max(1, int(round(len(g) * frac))), random_state=SEED)
             for _, g in df.groupby(["source_dataset", "label"])]
    return pd.concat(parts).sample(frac=1, random_state=SEED)


def predict(model, tok, texts, max_len, bs=32):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = {k: v.to(model.device) for k, v in head_tail_ids(tok, texts[i : i + bs], max_len).items()}
            out.append(torch.softmax(model(**b).logits.float(), -1)[:, 1].cpu().numpy())
    model.train()
    return np.concatenate(out)


def main(a):
    torch.manual_seed(SEED)
    dev = device()
    train, val, test, hold = (load_split(s) for s in ("train", "val", "test", "holdout"))
    train = stratified_cap(train, a.max_train)
    val_eval = stratified_cap(val, a.max_val)
    log.info("device=%s train=%d val(eval)=%d test=%d holdout=%d", dev, len(train), len(val_eval), len(test), len(hold))

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label={0: "fake", 1: "real"}, label2id={"fake": 0, "real": 1}).to(dev)

    texts, labels = train["full_text"].tolist(), train["label"].values

    def collate(idx):
        b = head_tail_ids(tok, [texts[i] for i in idx], a.max_len)
        b["labels"] = torch.tensor(labels[idx], dtype=torch.long)
        return b

    loader = DataLoader(np.arange(len(texts)), batch_size=a.bs, shuffle=True, collate_fn=collate)
    steps = math.ceil(len(loader) / a.accum) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    out_dir = MODELS_DIR / "transformer"
    best_f1, history, bad_epochs = -1.0, [], 0
    train_probe = stratified_cap(train, 2000)  # for train-vs-val gap (overfitting check)
    model.train()
    t0 = time.time()
    for ep in range(a.epochs):
        running = 0.0
        for step, batch in enumerate(loader):
            batch = {k: v.to(dev) for k, v in batch.items()}
            loss = model(**batch).loss / a.accum
            loss.backward()
            running += loss.item() * a.accum
            if (step + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if (step + 1) % 200 == 0:
                el = time.time() - t0
                log.info("ep %d step %d/%d loss %.4f  (%.1f it/s, %.0f min elapsed)", ep, step + 1, len(loader),
                         running / 200, (ep * len(loader) + step + 1) / el, el / 60)
                running = 0.0
        p_val = predict(model, tok, val_eval["full_text"].tolist(), a.max_len)
        m = compute_metrics(val_eval["label"], p_val)
        p_tr = predict(model, tok, train_probe["full_text"].tolist(), a.max_len)
        tr_acc = float(((p_tr >= 0.5).astype(int) == train_probe["label"].values).mean())
        history.append({"epoch": ep, "train_accuracy": tr_acc, **{k: m[k] for k in ("accuracy", "f1_macro", "roc_auc")},
                        "gap": tr_acc - m["accuracy"]})
        log.info("epoch %d: %s", ep, history[-1])
        if m["f1_macro"] > best_f1 + 1e-4:
            best_f1, bad_epochs = m["f1_macro"], 0
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= a.patience:
                log.info("early stopping: validation F1 stopped improving")
                break

    clf = TransformerClassifier(out_dir, a.max_len)
    res = {"base_model": a.model, "max_len": a.max_len, "train_rows": len(train), "epochs": a.epochs,
           "train_minutes": round((time.time() - t0) / 60, 1), "history": history}
    for split, d in (("val", val), ("test", test), ("holdout", hold)):
        t = time.time()
        p = clf.predict_proba(d["full_text"].tolist(), batch_size=32)
        if split == "test":
            res["latency_ms_per_doc_batched"] = (time.time() - t) / len(d) * 1000
            res["test"] = compute_metrics(d["label"], p)
            res["overfitting"] = {"best_epoch_history": history,
                                  "final_train_accuracy": history[-1]["train_accuracy"], "test_accuracy": res["test"]["accuracy"]}
            res["test_by_source"] = per_group_metrics(d, p)
            res["test_by_text_type"] = per_group_metrics(d, p, "text_type")
        if split == "holdout" and len(d):
            res["holdout_by_source"] = per_group_metrics(d, p)
        pd.DataFrame({"id": d["id"].values, "p_transformer": p}).to_parquet(
            PROCESSED_DIR / f"preds_transformer_{split}.parquet", index=False)
    update_metrics("transformer", res)
    log.info("test: %s", {k: round(v, 4) for k, v in res["test"].items() if isinstance(v, float)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilroberta-base")
    ap.add_argument("--max-len", dest="max_len", type=int, default=256)
    ap.add_argument("--max-train", dest="max_train", type=int, default=60000)
    ap.add_argument("--max-val", dest="max_val", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--patience", type=int, default=1)
    main(ap.parse_args())
