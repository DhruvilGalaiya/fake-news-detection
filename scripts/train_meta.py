"""Phase 4d - stacked meta-model ("content brain").

Trains on the validation split (out-of-sample base-model probabilities), evaluated on test + holdout.
Compares: SVM alone, transformer alone, simple average, meta-model with and without signals.
    python scripts/train_meta.py
"""

from __future__ import annotations

import logging

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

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
    return pd.concat([df.reset_index(drop=True), sig.reset_index(drop=True)], axis=1)


def make_lgbm():
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=SEED, verbose=-1)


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
        model = CalibratedClassifierCV(make_lgbm(), method="isotonic", cv=5).fit(val[cols], val["label"])
        p = model.predict_proba(test[cols])[:, 1]
        m = compute_metrics(test["label"], p)
        res["variants"][name] = {
            "test": m,
            "test_by_source": per_group_metrics(test, p),
            "test_by_text_type": per_group_metrics(test, p, "text_type"),
            "holdout_by_source": per_group_metrics(hold, model.predict_proba(hold[cols])[:, 1]) if len(hold) else {},
        }
        log.info("%-15s test acc=%.4f f1=%.4f auc=%.4f ece=%.4f", name, m["accuracy"], m["f1_macro"], m["roc_auc"], m["ece"])
        if name != "signals_only" and m["f1_macro"] > best_f1:
            best_model, best_name, best_f1 = model, name, m["f1_macro"]

    # feature importance from an uncalibrated fit (for the report)
    imp_model = make_lgbm().fit(val[variants["meta_full"]], val["label"])
    res["feature_importance_gain"] = dict(sorted(
        zip(variants["meta_full"], imp_model.booster_.feature_importance("gain").round(1).tolist(), strict=True),
        key=lambda kv: -kv[1]))
    res["selected"] = best_name

    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": variants[best_name]}, META_PATH)
    test_p = best_model.predict_proba(test[variants[best_name]])[:, 1]
    pd.DataFrame({"id": test["id"], "p_meta": test_p}).to_parquet(PROCESSED_DIR / "preds_meta_test.parquet", index=False)
    if len(hold):
        pd.DataFrame({"id": hold["id"], "p_meta": best_model.predict_proba(hold[variants[best_name]])[:, 1]}).to_parquet(
            PROCESSED_DIR / "preds_meta_holdout.parquet", index=False)
    update_metrics("meta", res)
    log.info("selected %s -> %s", best_name, META_PATH)


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
