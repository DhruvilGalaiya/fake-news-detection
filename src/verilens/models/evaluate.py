"""Shared metrics + a JSON metrics store (reports/metrics.json)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from verilens.config import PROCESSED_DIR, REPORTS_DIR

METRICS_PATH = REPORTS_DIR / "metrics.json"


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (p > lo) & (p <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def compute_metrics(y_true, p_real, threshold: float = 0.5) -> dict:
    """y_true: 1 = real, 0 = fake. p_real: probability of the *real* class.
    Precision/recall are reported for the FAKE class (the one we want to catch) + macro F1."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(p_real, dtype=float), 0, 1)
    pred = (p >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_fake": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "recall_fake": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "f1_fake": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),  # rows: true fake, true real
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc_fake"] = float(average_precision_score(1 - y, 1 - p))
        out["ece"] = expected_calibration_error(y, p)
    return out


def per_group_metrics(df: pd.DataFrame, p_real, group_col: str = "source_dataset") -> dict:
    res = {}
    df = df.assign(_p=np.asarray(p_real))
    for g, part in df.groupby(group_col):
        res[str(g)] = compute_metrics(part["label"], part["_p"])
    return res


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_DIR / f"{name}.parquet")


def update_metrics(section: str, payload: dict, path: Path = METRICS_PATH) -> None:
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = payload
    path.write_text(json.dumps(data, indent=2))


def read_metrics(path: Path = METRICS_PATH) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}
