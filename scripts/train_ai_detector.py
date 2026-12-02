"""Phase 3b - benchmark AI-text detectors and train the fuser.

Data
* gsingh1-py/train: human news stories + rewrites by GPT-4o, Llama-3-8B, Qwen-2-72B, Mistral-7B, Gemma-2-9B,
  Yi-Large, split by story so a human original and its rewrites never cross splits.
* MAGE test set (10 domains, 27 generators), split in half: one half joins fuser training, one half is a
  held-out mixed-domain test.
* OOD: MAGE unseen-GPT set and its paraphrased version (paraphrase attack); never used for training.

Overfitting control: v1 of this script trained only on gsingh news and scored 100% in-domain but 83% on OOD
sets with 20% of human text flagged. That is domain overfitting (and the pretrained Fakespot detector alone
scores AUC 1.0 on gsingh, suggesting it saw similar rewrites). v2 trains on mixed domains, regularises the
fuser, picks the warning threshold on validation data for <=5% human false positives, and reports OOD results
as the headline.

    python scripts/train_ai_detector.py
"""

from __future__ import annotations

import argparse
import logging
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from verilens.config import DATA_DIR, MODELS_DIR, SEED
from verilens.features.ai_detect import AITextDetector
from verilens.models.evaluate import update_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ai_detector")


def balanced_from_groups(df: pd.DataFrame, groups, rng) -> pd.DataFrame:
    rows = []
    for g in groups:
        part = df[df["group"] == g]
        human = part[part["ai_label"] == 0]
        ai = part[part["ai_label"] == 1]
        if len(human) and len(ai):
            rows.append(human.iloc[[0]])
            rows.append(ai.sample(1, random_state=int(rng.integers(1e9))))
    return pd.concat(rows, ignore_index=True)


def main(a):
    rng = np.random.default_rng(SEED)
    news = pd.read_parquet(DATA_DIR / "interim" / "ai_news.parquet")
    news = news[news["text"].str.split().str.len().between(80, 1500)]
    groups = news["group"].unique()
    rng.shuffle(groups)
    train = balanced_from_groups(news, groups[: a.groups_train], rng)
    test = balanced_from_groups(news, groups[a.groups_train : a.groups_train + a.groups_test], rng)
    mage = pd.read_parquet(DATA_DIR / "interim" / "mage.parquet")
    mage = mage[mage["text"].str.split().str.len() >= 80]
    mt = mage[mage["source_dataset"] == "mage_test"]
    mt = pd.concat([g.sample(a.mage // 2, random_state=SEED) for _, g in mt.groupby("ai_label")]).sample(frac=1, random_state=SEED)
    mage_train, mage_test = mt.iloc[: len(mt) // 2], mt.iloc[len(mt) // 2 :]
    ood = {}
    for name in ("test_ood_set_gpt", "test_ood_set_gpt_para"):
        d = mage[mage["source_dataset"] == f"mage_{name}"]
        ood[name] = pd.concat([g.sample(min(len(g), a.ood // 2), random_state=SEED) for _, g in d.groupby("ai_label")])
    sets = {"train_news": train, "test": test, "train_mage": mage_train, "test_mage_mixed": mage_test, **ood}
    log.info("sizes %s", {k: len(v) for k, v in sets.items()})

    det = AITextDetector(fuser_path=MODELS_DIR / "__none__")
    t = time.time()
    feats = {}
    cache = DATA_DIR / "processed" / "ai_features"
    cache.mkdir(parents=True, exist_ok=True)
    for name, df in sets.items():
        f = cache / f"{name}_{len(df)}.parquet"
        if f.exists():
            feats[name] = pd.read_parquet(f)
        else:
            feats[name] = pd.DataFrame(det.features(df["text"].tolist())).fillna(0.0)
            feats[name].to_parquet(f, index=False)
        log.info("features %s done (%.0fs)", name, time.time() - t)
    cols = list(feats["train_news"].columns)
    train = pd.concat([train, mage_train], ignore_index=True)
    feats["train"] = pd.concat([feats["train_news"], feats["train_mage"]], ignore_index=True)
    ood = {"test_mage_mixed": mage_test, **ood}

    res = {"generators_in_test": test.loc[test.ai_label == 1, "generator"].value_counts().to_dict(), "single_features": {}}
    for c in cols:
        sign = 1 if c.startswith("det_") else -1  # lower perplexity = more AI-like
        res["single_features"][c] = {n: float(roc_auc_score(d["ai_label"], sign * feats[n][c]))
                                     for n, d in [("test", test), *ood.items()]}
    fuser = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    # warning threshold: 5-fold out-of-fold scores on the training pool, highest-recall cut with <=5% human FPR
    from sklearn.model_selection import cross_val_predict
    oof = cross_val_predict(fuser, feats["train"][cols], train["ai_label"], cv=5, method="predict_proba")[:, 1]
    human = oof[train["ai_label"].values == 0]
    threshold = float(np.quantile(human, 0.95))
    res["warning_threshold"] = threshold
    fuser.fit(feats["train"][cols], train["ai_label"])
    tr_p = fuser.predict_proba(feats["train"][cols])[:, 1]
    res["train_accuracy@0.5"] = float(accuracy_score(train["ai_label"], tr_p >= 0.5))
    res["fused"] = {}
    for n, d in [("test", test), *ood.items()]:
        p = fuser.predict_proba(feats[n][cols])[:, 1]
        res["fused"][n] = {"roc_auc": float(roc_auc_score(d["ai_label"], p)),
                           "accuracy@0.5": float(accuracy_score(d["ai_label"], p >= 0.5)),
                           "ai_recall@threshold": float((p[d["ai_label"].values == 1] >= threshold).mean()),
                           "human_false_positive_rate@threshold": float((p[d["ai_label"].values == 0] >= threshold).mean())}
    # per generator recall at 0.5 on the in-domain test
    p_test = fuser.predict_proba(feats["test"][cols])[:, 1]
    res["recall_by_generator@0.5"] = {g: float((p_test[(test.generator == g).values] >= 0.5).mean())
                                      for g in test.loc[test.ai_label == 1, "generator"].unique()}
    for k, v in res["single_features"].items():
        log.info("%-18s %s", k, {n: round(x, 3) for n, x in v.items()})
    log.info("fused %s", res["fused"])

    out = MODELS_DIR / "ai_detector"
    out.mkdir(parents=True, exist_ok=True)
    res["note"] = ("'test' (gsingh news, held-out stories) is near-perfect for every detector and likely overlaps the "
                   "pretrained detectors' own training data; treat test_mage_mixed and the two OOD sets as the real benchmark.")
    joblib.dump({"model": fuser, "features": cols, "detectors": list(det.detectors), "use_ppl": det.use_ppl,
                 "threshold": threshold}, out / "fuser.joblib")
    update_metrics("ai_detector", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups-train", dest="groups_train", type=int, default=300)
    ap.add_argument("--groups-test", dest="groups_test", type=int, default=200)
    ap.add_argument("--mage", type=int, default=800)
    ap.add_argument("--ood", type=int, default=600)
    main(ap.parse_args())
