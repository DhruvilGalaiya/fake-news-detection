"""Phase 4d - stacked meta-model ("content brain").

Trains on the validation split (out-of-sample base-model probabilities), evaluated on test + holdout.
Compares: SVM alone, transformer alone, simple average, meta-model with and without signals.
    python scripts/train_meta.py
"""

from __future__ import annotations

import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from verilens.config import PROCESSED_DIR, SEED
from verilens.models.evaluate import compute_metrics, load_split, per_group_metrics, update_metrics
from verilens.models.meta import META_PATH, signal_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("meta")


def assemble(split: str) -> pd.DataFrame:
    df = load_split(split)
    for kind in ("classical", "transformer", "lstm"):
        p = PROCESSED_DIR / f"preds_{kind}_{split}.parquet"
        if p.exists():
            df = df.merge(pd.read_parquet(p), on="id", how="left")
    sig = signal_frame(df["full_text"].tolist(), df["title"].fillna("").tolist())
    df = df.drop(columns=[c for c in sig.columns if c in df.columns])  # e.g. n_words: keep the signal version
    return pd.concat([df.reset_index(drop=True), sig.reset_index(drop=True)], axis=1)


def make_gbm():
    # sklearn's histogram GBM (LightGBM-style); no OpenMP system dependency, so it runs anywhere
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=30,
                                          l2_regularization=1.0, early_stopping=False, random_state=SEED)


def main():
    val, test, hold = assemble("val"), assemble("test"), assemble("holdout")
    has_tr = "p_transformer" in val.columns
    sig_cols = [c for c in signal_frame(["x"]).columns]
    base = ["p_linear_svm"] + (["p_transformer"] if has_tr else [])
    variants = {"meta_base_only": base, "meta_full": base + sig_cols, "signals_only": sig_cols}

    res = {"features": base + sig_cols, "variants": {}, "baselines": {}}
    for name, col in [("linear_svm", "p_linear_svm"), ("transformer", "p_transformer"), ("bilstm", "p_bilstm")]:
        if col in test.columns:
            res["baselines"][name] = {"test": compute_metrics(test["label"], test[col]),
                                      "holdout_by_source": per_group_metrics(hold, hold[col]) if len(hold) else {}}
    if has_tr:
        avg_t = (test["p_linear_svm"] + test["p_transformer"]) / 2
        res["baselines"]["average_svm_transformer"] = {"test": compute_metrics(test["label"], avg_t)}

    best_model, best_name, best_f1 = None, None, -1
    for name, cols in variants.items():
        model = CalibratedClassifierCV(make_gbm(), method="isotonic", cv=5).fit(val[cols], val["label"])
        p = model.predict_proba(test[cols])[:, 1]
        m = compute_metrics(test["label"], p)
        fit_acc = float(((model.predict_proba(val[cols])[:, 1] >= 0.5).astype(int) == val["label"].values).mean())
        res["variants"][name] = {
            "test": m,
            "overfitting": {"fit_split_accuracy": fit_acc, "test_accuracy": m["accuracy"], "gap": fit_acc - m["accuracy"]},
            "test_by_source": per_group_metrics(test, p),
            "test_by_text_type": per_group_metrics(test, p, "text_type"),
            "holdout_by_source": per_group_metrics(hold, model.predict_proba(hold[cols])[:, 1]) if len(hold) else {},
        }
        log.info("%-15s test acc=%.4f f1=%.4f auc=%.4f ece=%.4f", name, m["accuracy"], m["f1_macro"], m["roc_auc"], m["ece"])
        if name != "signals_only" and m["f1_macro"] > best_f1:
            best_model, best_name, best_f1 = model, name, m["f1_macro"]

    # permutation importance (drop in test macro-F1 when a feature is shuffled) of an uncalibrated fit
    cols = variants["meta_full"]
    imp_model = make_gbm().fit(val[cols], val["label"])
    pi = permutation_importance(imp_model, test[cols], test["label"], scoring="f1_macro", n_repeats=3,
                                random_state=SEED, n_jobs=1)
    res["feature_importance"] = dict(sorted(zip(cols, pi.importances_mean.round(5).tolist(), strict=True),
                                            key=lambda kv: -kv[1]))
    res["selected"] = best_name

    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": variants[best_name]}, META_PATH)
    test_p = best_model.predict_proba(test[variants[best_name]])[:, 1]
    pd.DataFrame({"id": test["id"], "p_meta": test_p}).to_parquet(PROCESSED_DIR / "preds_meta_test.parquet", index=False)
    if len(hold):
        pd.DataFrame({"id": hold["id"], "p_meta": best_model.predict_proba(hold[variants[best_name]])[:, 1]}).to_parquet(
            PROCESSED_DIR / "preds_meta_holdout.parquet", index=False)
    flags = [f"{n}: {sl} accuracy {r['accuracy']:.3f} (n={r['n']})" for n, v in res["variants"].items()
             for key in ("test_by_source", "test_by_text_type") for sl, r in v[key].items()
             if r["accuracy"] > 0.95 and r["n"] >= 200]
    flags += [f"{n}: overall {v['test']['accuracy']:.3f}" for n, v in res["variants"].items() if v["test"]["accuracy"] > 0.95]
    res["accuracy_above_95_flags"] = flags
    for f in flags:
        log.warning("ABOVE 95%%: %s", f)
    update_metrics("meta", res)
    log.info("selected %s -> %s", best_name, META_PATH)


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
