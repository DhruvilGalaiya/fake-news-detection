"""Natural-language-inference stance detection: does an evidence passage support or refute a claim?

Model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (trained on MNLI + FEVER fact verification + ANLI).
premise = evidence passage, hypothesis = claim.
"""

from __future__ import annotations

import logging
import threading

import numpy as np

from verilens.config import device, gpu_exclusive

log = logging.getLogger(__name__)
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class NLIScorer:
    def __init__(self, model_name: str = NLI_MODEL):
        self.model_name = model_name
        self._tok = self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    log.info("loading NLI model %s", self.model_name)
                    self._tok = AutoTokenizer.from_pretrained(self.model_name)
                    self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).to(device()).eval()
                    id2label = {i: lbl.lower() for i, lbl in self._model.config.id2label.items()}
                    self._idx = {name: next(i for i, lbl in id2label.items() if lbl.startswith(name))
                                 for name in ("entail", "neutral", "contra")}
        return self._tok, self._model


    @gpu_exclusive
    def score(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> list[dict[str, float]]:
        """pairs: (premise/evidence, hypothesis/claim) -> [{'entailment','neutral','contradiction'}]"""
        import torch

        if not pairs:
            return []
        tok, model = self._load()
        out = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i : i + batch_size]
            enc = tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first", max_length=320,
                      padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            for row in probs:
                out.append({"entailment": float(row[self._idx["entail"]]), "neutral": float(row[self._idx["neutral"]]),
                            "contradiction": float(row[self._idx["contra"]])})
        return out


def stance_from_nli(nli: dict[str, float], relevance: float) -> tuple[str, float]:
    """Turn NLI probabilities + retrieval relevance into a stance label and strength (0-1)."""
    e, c = nli["entailment"], nli["contradiction"]
    gate = float(np.clip((relevance - 0.35) / 0.35, 0, 1))  # irrelevant passages can't support/refute
    if e >= 0.55 and e > c:
        return "supports", e * gate
    if c >= 0.6 and c > e:
        return "refutes", c * gate
    return "unrelated", 0.0
