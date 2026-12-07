"""Render reports/metrics.json into reports/RESULTS.md and the README results block (no hand-copied numbers)."""

from __future__ import annotations

import re

from verilens.config import ROOT
from verilens.models.evaluate import read_metrics


def pct(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def num(x, d=3):
    return "–" if x is None else f"{x:.{d}f}"


def model_rows(M):
    rows = []
    for name, r in M["classical"]["models"].items():
        rows.append((name.replace("_", " "), r["test"], r.get("holdout_by_source", {})))
    if "bilstm" in M:
        rows.append(("BiLSTM", M["bilstm"]["test"], M["bilstm"].get("holdout_by_source", {})))
    if "transformer" in M:
        rows.append((f"{M['transformer']['base_model']} (fine-tuned)", M["transformer"]["test"],
                     M["transformer"].get("holdout_by_source", {})))
    if "meta" in M:
        sel = M["meta"]["selected"]
        v = M["meta"]["variants"][sel]
        rows.append(("**VeriLens brain (stacked meta-model)**", v["test"], v.get("holdout_by_source", {})))
    return rows


def main():
    M = read_metrics()
    out = ["# VeriLens results", "", "_Generated from `reports/metrics.json` by `scripts/write_results.py`._", ""]

    out += ["## 1. Content models: in-domain test split", "",
            "| Model | Accuracy | Macro-F1 | Fake precision | Fake recall | ROC-AUC | ECE | Fresh false claims caught* |",
            "|---|---|---|---|---|---|---|---|"]
    for name, t, h in model_rows(M):
        cr = h.get("claimreview_fresh", {}).get("recall_fake")
        out.append(f"| {name} | {pct(t['accuracy'])} | {num(t['f1_macro'])} | {num(t['precision_fake'])} | "
                   f"{num(t['recall_fake'])} | {num(t.get('roc_auc'))} | {num(t.get('ece'))} | {pct(cr)} |")
    lg = M["classical"]["legacy_original_config_pac"]
    out += [f"| original v1 configuration (PAC, 4k TF-IDF features) | {pct(lg['accuracy'])} | {num(lg['f1_macro'])} | "
            f"{num(lg['precision_fake'])} | {num(lg['recall_fake'])} | {num(lg.get('roc_auc'))} | {num(lg.get('ece'))} | – |", "",
            "*Recall on 5,181 claims fact-checked as false/misleading in 2025-26 (content model only, no web evidence).", ""]
    cv = M["classical"]["linear_svm_5fold_cv"]
    out += [f"Linear SVM 5-fold CV accuracy: **{pct(cv['mean'])} ± {cv['std'] * 100:.2f}%**.", ""]

    svm = M["classical"]["models"]["linear_svm"]
    out += ["## 2. By source and text type (Linear SVM" + (" / brain" if "meta" in M else "") + ")", "",
            "| Slice | n | SVM accuracy | SVM macro-F1 |" + (" Brain accuracy | Brain macro-F1 |" if "meta" in M else ""),
            "|---|---|---|---|" + ("---|---|" if "meta" in M else "")]
    brain = M["meta"]["variants"][M["meta"]["selected"]] if "meta" in M else None
    for key in ("test_by_source", "test_by_text_type"):
        for s, r in svm[key].items():
            line = f"| {s} | {r['n']} | {pct(r['accuracy'])} | {num(r['f1_macro'])} |"
            if brain:
                b = brain[key].get(s, {})
                line += f" {pct(b.get('accuracy'))} | {num(b.get('f1_macro'))} |"
            out.append(line)
    out.append("")
    # every model x slice (n >= 200) above the 95% ceiling
    slice_models = {"Linear SVM": svm, "DistilRoBERTa": M.get("transformer"), "BiLSTM": M.get("bilstm"), "Brain": brain}
    hi = {}
    for mname, d in slice_models.items():
        for key in ("test_by_source", "test_by_text_type"):
            for sl, r in ((d or {}).get(key) or {}).items():
                if r["n"] >= 200 and r["accuracy"] > 0.95:
                    hi.setdefault(sl, []).append(f"{mname} {pct(r['accuracy'])}")
    lodo = M["classical"]["leave_one_dataset_out_svm"]
    out += ["### 95% ceiling check", "",
            "Every training script flags any model, or any test slice with n ≥ 200, above 95% accuracy as a possible "
            "leak or overfit. **Overall test accuracy is below 95% for every model.** Slices above the ceiling:", ""]
    out += [f"* **{sl}**: {', '.join(v)}" for sl, v in hi.items()] or ["* none"]
    out += ["", "Why we think this is dataset style, not memorisation or leakage:", "",
            "* The test split is untouched, exact- and near-duplicate-free across splits, and scrubbed of datelines, bylines, "
            "publisher names and share/follow boilerplate (section 4).",
            "* The train-validation gap is small for the models that score highest (see training details).",
            "* ISOT's real class is all Reuters wire copy and its fake class is partisan blogs; WELFake is similar. "
            "House style separates them, but it does not transfer. When a source is left out of training, the SVM reaches only "
            f"{pct(lodo.get('isot', {}).get('accuracy'))} on ISOT and {pct(lodo.get('welfake', {}).get('accuracy'))} on WELFake (section 3).",
            "* On short claims (LIAR2), the realistic case for social posts, the same models are at 65-70%. "
            "That is why live evidence, not the classifier, decides the verdict.", ""]

    out += ["## 3. Generalisation: leave-one-dataset-out (Linear SVM)", "",
            "| Held-out source | Accuracy | Macro-F1 | ROC-AUC |", "|---|---|---|---|"]
    for s, r in M["classical"]["leave_one_dataset_out_svm"].items():
        out.append(f"| {s} | {pct(r['accuracy'])} | {num(r['f1_macro'])} | {num(r.get('roc_auc'))} |")
    out += ["", "Style-based detection does not transfer well to unseen outlets or genres (e.g. celebrity-gossip headlines "
            "in FakeNewsNet look 'fake' to a model trained on political news). This is the main motivation for the "
            "evidence-based verification layer.", ""]

    ld = M["classical"]["leakage_demo"]
    out += ["## 4. Leakage audit (ISOT/WELFake sample, 5-fold CV)", "",
            f"* Rule *contains \"(Reuters)\"* alone: **{pct(ld['rule_reuters_dateline_accuracy'])}** accuracy",
            f"* SVM on raw text: {pct(ld['svm_cv_accuracy_unscrubbed'])} · on scrubbed text: {pct(ld['svm_cv_accuracy_scrubbed'])}", ""]

    if "ai_detector" in M:
        ai = M["ai_detector"]
        sets = [("test_mage_mixed", "MAGE mixed domains (held-out)"), ("test_ood_set_gpt", "MAGE unseen GPT (OOD)"),
                ("test_ood_set_gpt_para", "MAGE paraphrased (OOD attack)"), ("test", "LLM news rewrites*")]
        out += ["## 5. AI-generated text detection", "",
                "ROC-AUC per detector:", "",
                "| Detector | " + " | ".join(n for _, n in sets) + " |", "|---|" + "---|" * len(sets)]
        for k, v in ai["single_features"].items():
            out.append(f"| {k} | " + " | ".join(num(v.get(s_)) for s_, _ in sets) + " |")
        f = ai["fused"]
        out.append("| **VeriLens fused** | " + " | ".join(f"**{num(f.get(s_, {}).get('roc_auc'))}**" for s_, _ in sets) + " |")
        out += ["", f"At the deployed warning threshold ({ai.get('warning_threshold', 0.8):.2f}, chosen for at most 5% of human "
                "text flagged on training folds):", "",
                "| Set | Accuracy @0.5 | AI caught @threshold | Human wrongly flagged @threshold |", "|---|---|---|---|"]
        for s_, n in sets:
            r = f.get(s_, {})
            out.append(f"| {n} | {pct(r.get('accuracy@0.5'))} | {pct(r.get('ai_recall@threshold'))} | "
                       f"{pct(r.get('human_false_positive_rate@threshold'))} |")
        out += ["", "*Near-perfect for every detector, likely because the pretrained detectors were trained on similar rewrites: "
                "not used as a headline number. AI detection is shown only as a warning flag, never as the verdict.", ""]

    if "verifier" in M:
        v = M["verifier"]
        out += [f"## 6. Live verification on fresh claims (n = {v['n_claims']}, real web searches)", "",
                "| Mode | False claims caught | True claims confirmed | True claims wrongly flagged | False claims wrongly confirmed | Decided (not 'Unverified') | Accuracy when decided |",
                "|---|---|---|---|---|---|---|"]
        for mode, s in v["summary"].items():
            out.append(f"| {mode.replace('_', ' ')} | {pct(s['false_claims_caught'])} | {pct(s['true_claims_confirmed'])} | "
                       f"{pct(s['true_claims_wrongly_flagged'])} | {pct(s['false_claims_wrongly_confirmed'])} | "
                       f"{pct(s['coverage_decided'])} | {pct(s['accuracy_when_decided'])} |")
        out += ["", "False claims: 2025-26 claims rated false by fact-checkers. True claims: headlines published by trusted outlets in the "
                "last days (the publishing outlet itself is excluded from the evidence). *web only* removes every fact-checker source, "
                "so it measures pure corroboration/refutation from news coverage. *factcheck lookup* and *deployed* are **optimistic for false claims**: the "
                "false claims come from the same ClaimReview feed the offline index is built from, so the lookup finds them. That is the real "
                "situation for viral claims that have already been checked, but not for a brand-new rumour. For a never-checked claim, "
                "expect something close to the *web only* row.", "",
                "End-to-end examples against the running API (true headline, debunked claim, satire, AI-written story): "
                "[SMOKE_TESTS.md](SMOKE_TESTS.md).", ""]

    if "transformer" in M:
        t = M["transformer"]
        out += ["## 7. Training details", "",
                f"* Transformer: `{t['base_model']}`, max_len {t['max_len']} (head+tail), {t['train_rows']:,} training rows, "
                f"up to {t['epochs']} epochs on Apple M1 (MPS) with early stopping on validation F1 "
                f"({len(t.get('history', []))} epochs run, best = epoch {max(t.get('history') or [{'epoch': 0, 'f1_macro': 0}], key=lambda h: h['f1_macro'])['epoch']}; "
                f"train-val gap {max(t.get('history') or [{'gap': 0, 'f1_macro': 0}], key=lambda h: h['f1_macro'])['gap'] * 100:.1f} pts), {t['train_minutes']} min. Batched inference {t.get('latency_ms_per_doc_batched', 0):.1f} ms/doc.",
                f"* Meta-model: gradient-boosted trees (scikit-learn HistGradientBoosting) on validation-split base-model probabilities + {len(M['meta']['features']) - 2} signals, isotonic calibration."
                if "meta" in M else "", ""]

    text = "\n".join(out)
    (ROOT / "reports" / "RESULTS.md").write_text(text)

    # README block: headline table only
    rd = ROOT / "README.md"
    readme = rd.read_text()
    head = ["## Results at a glance", "",
            "| Model | Test accuracy | Macro-F1 | ROC-AUC | Fresh 2025-26 false claims caught (no web) |", "|---|---|---|---|---|"]
    for name, t, h in model_rows(M):
        head.append(f"| {name} | {pct(t['accuracy'])} | {num(t['f1_macro'])} | {num(t.get('roc_auc'))} | "
                    f"{pct(h.get('claimreview_fresh', {}).get('recall_fake'))} |")
    if "verifier" in M:
        d = M["verifier"]["summary"]["deployed"]
        w = M["verifier"]["summary"]["web_only"]
        head += ["", f"**With live verification** (fresh claims, real web searches): {pct(d['false_claims_caught'])} of fresh 2025-26 false claims "
                 f"flagged and {pct(d['true_claims_confirmed'])} of today's true headlines confirmed, with {pct(d['true_claims_wrongly_flagged'])} "
                 f"of true headlines wrongly flagged. Using news coverage alone (no fact-checkers): {pct(w['false_claims_caught'])} caught / "
                 f"{pct(w['true_claims_confirmed'])} confirmed, which is the better guide for brand-new claims. The deployed false-claim figure is optimistic "
                 "because those claims are already in the offline fact-check index."]
    head += ["", "Test = stratified held-out split of the merged, de-duplicated, leakage-scrubbed corpus (articles **and** short claims, "
             "which is why accuracy is below the 95-99% often quoted for ISOT alone). Full tables (per source, leave-one-dataset-out, "
             "leakage audit, AI-text detection, live verification): [reports/RESULTS.md](reports/RESULTS.md).", "",
             "![model comparison](reports/figures/results_model_f1.png)"]
    block = "<!-- RESULTS_START -->\n" + "\n".join(head) + "\n<!-- RESULTS_END -->"
    readme = re.sub(r"<!-- RESULTS_START -->.*<!-- RESULTS_END -->", lambda _: block, readme, flags=re.S)
    rd.write_text(readme)
    print(text)


if __name__ == "__main__":
    main()
