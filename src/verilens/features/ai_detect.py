"""AI-generated-text likelihood.

Combines (a) pretrained open detectors and (b) perplexity / burstiness from a small causal LM
(LLM text tends to have low, uniform perplexity). A logistic-regression "fuser" trained on
human-vs-LLM *news* (scripts/train_ai_detector.py) turns these into one calibrated probability.

Detector output is a signal, never a verdict: paraphrased or lightly edited LLM text is often missed,
and non-native human writing is sometimes flagged.
"""

from __future__ import annotations

import logging
import math
import threading

import joblib
import numpy as np

from verilens.config import MODELS_DIR, device, gpu_exclusive
from verilens.features.clean import split_sentences

log = logging.getLogger(__name__)

DETECTORS = {
    "fakespot": "fakespot-ai/roberta-base-ai-text-detection-v1",
    "tabularis": "tabularisai/ai-text-detection",
}
PPL_MODEL = "openai-community/gpt2"
AI_WORDS = ("ai", "machine", "generated", "fake", "gpt", "llm", "label_1", "artificial")


class AITextDetector:
    def __init__(self, detectors: tuple[str, ...] = ("fakespot", "tabularis"), use_ppl: bool = True,
                 fuser_path=MODELS_DIR / "ai_detector" / "fuser.joblib"):
        self.detectors = detectors
        self.use_ppl = use_ppl
        self._pipes: dict = {}
        self._lm = None
        self._lock = threading.Lock()
        self.fuser, self.threshold = None, 0.8
        if fuser_path.exists():
            bundle = joblib.load(fuser_path)
            self.fuser, self.fuser_features = bundle["model"], bundle["features"]
            self.threshold = float(bundle.get("threshold", 0.8))  # tuned for <=5% human false positives
            self.detectors = tuple(bundle.get("detectors", detectors))
            self.use_ppl = bundle.get("use_ppl", use_ppl)

    # ------------------------------------------------------------------ detectors
    def _pipe(self, name):
        if name not in self._pipes:
            with self._lock:
                if name not in self._pipes:
                    from transformers import pipeline

                    log.info("loading AI detector %s", DETECTORS[name])
                    self._pipes[name] = pipeline("text-classification", model=DETECTORS[name], top_k=None,
                                                 device=device(), truncation=True, max_length=512)
        return self._pipes[name]

    @staticmethod
    def _ai_prob(scores: list[dict]) -> float:
        for d in scores:
            lab = d["label"].lower()
            if any(w == lab or w in lab.split("_") or lab.startswith(w) for w in AI_WORDS) and "human" not in lab:
                return float(d["score"])
        human = [d for d in scores if "human" in d["label"].lower() or d["label"].lower() == "label_0"]
        return 1.0 - float(human[0]["score"]) if human else float("nan")


    @gpu_exclusive
    def detector_probs(self, texts: list[str], batch_size: int = 8) -> dict[str, np.ndarray]:
        out = {}
        texts = [(t or " ")[:3000] for t in texts]
        for name in self.detectors:
            res = self._pipe(name)(texts, batch_size=batch_size)
            out[name] = np.array([self._ai_prob(r) for r in res], dtype=np.float32)
        return out

    # ------------------------------------------------------------------ perplexity
    def _load_lm(self):
        if self._lm is None:
            with self._lock:
                if self._lm is None:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer

                    tok = AutoTokenizer.from_pretrained(PPL_MODEL)
                    lm = AutoModelForCausalLM.from_pretrained(PPL_MODEL, torch_dtype=torch.float32).to(device()).eval()
                    self._lm = (tok, lm)
        return self._lm


    @gpu_exclusive
    def perplexity_features(self, text: str, max_tokens: int = 384) -> dict[str, float]:
        import torch

        tok, lm = self._load_lm()
        ids = tok(text[:4000], return_tensors="pt", truncation=True, max_length=max_tokens)["input_ids"].to(lm.device)
        if ids.shape[1] < 8:
            return {"log_ppl": float("nan"), "burstiness": float("nan"), "token_nll_std": float("nan")}
        with torch.no_grad():
            logits = lm(ids).logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:], reduction="none").cpu().numpy()
        # sentence-level perplexity variance ("burstiness") over the same window
        sents = split_sentences(tok.decode(ids[0]))
        sent_nll, pos = [], 0
        for s in sents:
            n = len(tok(s)["input_ids"])
            if n >= 4 and pos + n <= len(nll):
                sent_nll.append(float(nll[pos : pos + n].mean()))
            pos += n
        return {
            "log_ppl": float(nll.mean()),
            "burstiness": float(np.std(sent_nll)) if len(sent_nll) > 1 else 0.0,
            "token_nll_std": float(nll.std()),
        }

    # ------------------------------------------------------------------ public API
    def features(self, texts: list[str]) -> list[dict[str, float]]:
        probs = self.detector_probs(texts) if self.detectors else {}
        rows = []
        for i, t in enumerate(texts):
            row = {f"det_{k}": float(v[i]) for k, v in probs.items()}
            if self.use_ppl:
                row.update(self.perplexity_features(t))
            rows.append(row)
        return rows

    def predict(self, texts: list[str]) -> list[dict]:
        feats = self.features(texts)
        out = []
        for f in feats:
            if self.fuser is not None:
                x = np.array([[np.nan_to_num(f.get(k, 0.0), nan=0.0) for k in self.fuser_features]])
                p = float(self.fuser.predict_proba(x)[0, 1])
            else:
                dets = [v for k, v in f.items() if k.startswith("det_") and not math.isnan(v)]
                p = float(np.mean(dets)) if dets else 0.5
            n_words = len(texts[len(out)].split())
            out.append({
                "ai_probability": p,
                "reliable": n_words >= 80,  # detectors are unreliable on short snippets
                "flag": n_words >= 80 and p >= self.threshold,
                "features": f,
            })
        return out
