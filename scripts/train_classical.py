"""Phase 4a - classical models: leakage demo, PAC / LogReg / Linear SVM / Complement NB,
validation-based tuning, calibration, 5-fold CV, per-source, leave-one-dataset-out and holdout eval.

    python scripts/train_classical.py [--fast]
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from verilens.config import PROCESSED_DIR, SEED
from verilens.data.leakage import scrub
from verilens.models.classical import ClassicalModel, TfidfFeaturizer, prep
from verilens.models.evaluate import compute_metrics, load_split, per_group_metrics, update_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("classical")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def scores(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return sigmoid(clf.decision_function(X))


def leakage_demo() -> dict:
    """How much of ISOT/WELFake can be 'solved' by publisher artefacts alone?"""
    raw = pd.read_parquet(PROCESSED_DIR / "raw_unscrubbed_sample.parquet")
    y = raw["label"].values
    rule = raw["full_text"].str.contains(r"\((?:Reuters|AP)\)", regex=True).astype(int).values
    res = {"n": int(len(raw)), "rule_reuters_dateline_accuracy": float((rule == y).mean())}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for name, texts in (("unscrubbed", raw["full_text"]), ("scrubbed", raw["full_text"].map(scrub))):
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True)
        X = vec.fit_transform(texts.str.slice(0, 6000))
        res[f"svm_cv_accuracy_{name}"] = float(cross_val_score(LinearSVC(C=0.5), X, y, cv=cv).mean())
    log.info("leakage demo: %s", res)
    return res


def legacy_baseline(train, test) -> dict:
    """Original project's configuration (TF-IDF 4k features + stop-words, PAC C=0.1) on the new clean data."""
    vec = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=3, ngram_range=(1, 2), max_features=4000)
    Xtr = vec.fit_transform(prep(train["full_text"]))
    clf = PassiveAggressiveClassifier(C=0.1, max_iter=500, random_state=SEED).fit(Xtr, train["label"])
    p = sigmoid(clf.decision_function(vec.transform(prep(test["full_text"]))))
    return compute_metrics(test["label"], p)


def main(fast: bool = False) -> None:
    train, val, test, hold = (load_split(s) for s in ("train", "val", "test", "holdout"))
    if fast:
        train = train.sample(30000, random_state=SEED)
    log.info("train=%d val=%d test=%d holdout=%d", len(train), len(val), len(test), len(hold))
    results: dict = {"leakage_demo": leakage_demo()}

    t0 = time.time()
    feat = TfidfFeaturizer()
    Xtr = feat.fit_transform(prep(train["full_text"]))
    Xva, Xte, Xho = (feat.transform(prep(d["full_text"])) for d in (val, test, hold))
    ytr, yva = train["label"].values, val["label"].values
    log.info("tf-idf: %s features in %.0fs", Xtr.shape, time.time() - t0)

    grids = {
        "passive_aggressive": [PassiveAggressiveClassifier(C=c, max_iter=1000, random_state=SEED, average=True) for c in (0.01, 0.05, 0.1)],
        "logistic_regression": [LogisticRegression(C=c, max_iter=2000, solver="liblinear") for c in (4, 16, 32)],
        "linear_svm": [LinearSVC(C=c) for c in (0.1, 0.3, 1.0)],
        "complement_nb": [ComplementNB(alpha=a) for a in (0.01, 0.03, 0.1)],
    }
    best_models, model_rows = {}, {}
    for name, cands in grids.items():
        best, best_f1 = None, -1
        for clf in cands:
            t = time.time()
            clf.fit(Xtr, ytr)
            f1 = f1_score(yva, (scores(clf, Xva) >= 0.5).astype(int), average="macro")
            log.info("%-20s %-50s val F1=%.4f (%.0fs)", name, str(clf)[:50], f1, time.time() - t)
            if f1 > best_f1:
                best, best_f1 = clf, f1
        cal = CalibratedClassifierCV(FrozenEstimator(best), method="sigmoid").fit(Xva, yva)
        t = time.time()
        p_test = cal.predict_proba(Xte)[:, 1]
        latency_ms = (time.time() - t) / len(test) * 1000
        best_models[name] = (best, cal)
        sub = np.random.default_rng(SEED).choice(Xtr.shape[0], min(15000, Xtr.shape[0]), replace=False)
        train_acc = float(((cal.predict_proba(Xtr[sub])[:, 1] >= 0.5).astype(int) == ytr[sub]).mean())
        val_acc = float(((cal.predict_proba(Xva)[:, 1] >= 0.5).astype(int) == yva).mean())
        test_acc = float(((p_test >= 0.5).astype(int) == test["label"].values).mean())
        model_rows[name] = {
            "params": str(best),
            "val_f1_macro": float(best_f1),
            "overfitting": {"train_accuracy": train_acc, "val_accuracy": val_acc, "test_accuracy": test_acc,
                            "train_test_gap": train_acc - test_acc},
            "test": compute_metrics(test["label"], p_test),
            "test_by_source": per_group_metrics(test, p_test),
            "test_by_text_type": per_group_metrics(test, p_test, "text_type"),
            "holdout_by_source": per_group_metrics(hold, cal.predict_proba(Xho)[:, 1]) if len(hold) else {},
            "latency_ms_per_doc_vectorized": latency_ms,
        }
        log.info("%s test: %s", name, {k: round(v, 4) for k, v in model_rows[name]["test"].items() if isinstance(v, float)})
    results["models"] = model_rows

    # learning curve (Linear SVM): does more data help, and how wide is the train/val gap?
    curve = []
    rng = np.random.default_rng(SEED)
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        idx = rng.choice(Xtr.shape[0], int(Xtr.shape[0] * frac), replace=False)
        clf = LinearSVC(C=best_models["linear_svm"][0].C).fit(Xtr[idx], ytr[idx])
        tr_idx = idx[:15000]
        curve.append({"fraction": frac, "n": int(len(idx)),
                      "train_accuracy": float((clf.predict(Xtr[tr_idx]) == ytr[tr_idx]).mean()),
                      "val_accuracy": float((clf.predict(Xva) == yva).mean())})
        log.info("learning curve %s", curve[-1])
    results["learning_curve_svm"] = curve

    # 5-fold CV (report parity) for the SVM on the training matrix
    svm_best = best_models["linear_svm"][0]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(LinearSVC(C=svm_best.C), Xtr, ytr, cv=cv, scoring="accuracy", n_jobs=1)
    results["linear_svm_5fold_cv"] = {"mean": float(cv_scores.mean()), "std": float(cv_scores.std())}
    log.info("SVM 5-fold CV: %.4f ± %.4f", cv_scores.mean(), cv_scores.std())

    # leave-one-dataset-out: train on everything except source s, test on s
    lodo = {}
    for s in ["isot", "welfake", "liar2", "fakenewsnet"]:
        tr = train[train["source_dataset"] != s]
        te = test[test["source_dataset"] == s]
        if not len(te):
            continue
        f = TfidfFeaturizer(use_char=False)
        clf = LinearSVC(C=svm_best.C).fit(f.fit_transform(prep(tr["full_text"])), tr["label"])
        lodo[s] = compute_metrics(te["label"], sigmoid(clf.decision_function(f.transform(prep(te["full_text"])))))
        log.info("LODO %-12s acc=%.4f f1=%.4f", s, lodo[s]["accuracy"], lodo[s]["f1_macro"])
    results["leave_one_dataset_out_svm"] = lodo

    results["legacy_original_config_pac"] = legacy_baseline(train, test)
    log.info("legacy config: acc=%.4f", results["legacy_original_config_pac"]["accuracy"])

    # persist the deployable model (calibrated linear SVM) + predictions for the meta-model
    best_name = "linear_svm"
    model = ClassicalModel(featurizer=feat, clf=best_models[best_name][1], linear=best_models[best_name][0], name=best_name)
    model.featurizer.feature_names_cache = feat.feature_names
    model.save()
    for split, d, X in (("val", val, Xva), ("test", test, Xte), ("holdout", hold, Xho)):
        out = pd.DataFrame({"id": d["id"].values})
        for name, (_, cal) in best_models.items():
            out[f"p_{name}"] = cal.predict_proba(X)[:, 1]
        out.to_parquet(PROCESSED_DIR / f"preds_classical_{split}.parquet", index=False)

    # flag any evaluation slice above the 95% ceiling for investigation
    flags = []
    for name, r in model_rows.items():
        if r["test"]["accuracy"] > 0.95:
            flags.append(f"{name}: overall test accuracy {r['test']['accuracy']:.3f}")
        for key in ("test_by_source", "test_by_text_type"):
            for sl, m in r[key].items():
                if m["accuracy"] > 0.95 and m["n"] >= 200:
                    flags.append(f"{name}: {sl} accuracy {m['accuracy']:.3f} (n={m['n']})")
    results["accuracy_above_95_flags"] = flags
    for f in flags:
        log.warning("ABOVE 95%%: %s", f)
    update_metrics("classical", results)
    log.info("done - metrics in reports/metrics.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
