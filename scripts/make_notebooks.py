"""Generate the analysis notebooks (then execute them with nbconvert so outputs are saved).

    python scripts/make_notebooks.py && jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import json, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from verilens import viz
from verilens.config import PROCESSED_DIR, REPORTS_DIR
from verilens.models.evaluate import load_split, read_metrics
viz.setup()
REAL, FAKE = viz.REAL, viz.FAKE"""


def nb(cells):
    book = nbf.v4.new_notebook()
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    return book


EDA = [
    """md:# 01 · Exploratory data analysis

Unified corpus built by `scripts/build_dataset.py` from **ISOT, WELFake, LIAR2 (+LIAR), FakeNewsNet**, plus a
**fresh 2025-26 holdout** (Data Commons ClaimReview fact-checks + RSS articles) that no model is trained on.
Labels: `1 = real`, `0 = fake`. All text has been scrubbed of publisher artefacts (see §5).""",
    SETUP,
    """train, val, test, hold = (load_split(s) for s in ("train", "val", "test", "holdout"))
full = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
report = json.loads((PROCESSED_DIR / "build_report.json").read_text())
print({k: v for k, v in report["stages"].items()})
full.groupby(["source_dataset", "label"]).size().unstack().rename(columns={0: "fake", 1: "real"}).assign(total=lambda d: d.sum(1))""",
    """md:## 1. Class balance per source
Each source has a different balance and a different *kind* of text: long articles (ISOT, WELFake) vs. short political
claims (LIAR2) vs. headlines (FakeNewsNet). Splits are stratified on source × label so every test number below is
computed on the same mix.""",
    """counts = full.groupby(["source_dataset", "label"]).size().unstack().fillna(0)
order = counts.sum(1).sort_values().index
fig, ax = plt.subplots(figsize=(7.5, 3.4))
y = np.arange(len(order))
b1 = ax.barh(y - 0.2, counts.loc[order, 1], 0.38, color=REAL, label="real")
b2 = ax.barh(y + 0.2, counts.loc[order, 0], 0.38, color=FAKE, label="fake")
ax.set_yticks(y, order); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
viz.hbar_labels(ax, list(b1) + list(b2), "{:,.0f}")
ax.set_title("Samples per source and class (after de-duplication)"); ax.legend(loc="lower right")
viz.save(fig, "eda_class_balance"); plt.show()""",
    """md:## 2. Length: articles vs. claims
Text length is bimodal. Anything under 60 words is treated as a *claim* (headline / post / statement) and the brain
handles it differently, because style-based models are much weaker on short text.""",
    """fig, ax = plt.subplots(figsize=(7.5, 3.2))
bins = np.logspace(0.5, 4, 60)
for lbl, color, name in ((1, REAL, "real"), (0, FAKE, "fake")):
    ax.hist(full.loc[full.label == lbl, "n_words"].clip(3, 9999), bins=bins, histtype="step", lw=2, color=color, label=name)
ax.set_xscale("log"); ax.axvline(60, color=viz.TEXT_2, lw=1, ls="--"); ax.text(64, ax.get_ylim()[1] * 0.9, "claim | article", color=viz.TEXT_2, fontsize=8)
ax.set_xlabel("words (log scale)"); ax.set_ylabel("documents"); ax.set_title("Document length by class"); ax.legend()
viz.save(fig, "eda_length"); plt.show()
full.groupby(["text_type", "label"]).size().unstack()""",
    """md:## 3. Most discriminative words (χ² on unigrams+bigrams)""",
    """from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
sample = full.sample(30000, random_state=0)
cv = CountVectorizer(ngram_range=(1, 2), min_df=20, stop_words="english", max_features=40000, binary=True)
X = cv.fit_transform(sample.full_text.str.slice(0, 3000))
chi, _ = chi2(X, sample.label)
names = cv.get_feature_names_out()
rate_real = np.asarray(X[sample.label.values == 1].mean(0)).ravel(); rate_fake = np.asarray(X[sample.label.values == 0].mean(0)).ravel()
top = pd.DataFrame({"term": names, "chi2": chi, "real": rate_real, "fake": rate_fake}).sort_values("chi2", ascending=False)
fake_terms = top[top.fake > top.real].head(15); real_terms = top[top.real > top.fake].head(15)
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, d, color, title in ((axes[0], fake_terms, FAKE, "More frequent in fake"), (axes[1], real_terms, REAL, "More frequent in real")):
    ax.barh(d.term[::-1], d.chi2[::-1], color=color, height=0.6); ax.set_title(title); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.set_xlabel("χ² score")
fig.tight_layout(); viz.save(fig, "eda_top_terms"); plt.show()""",
    """md:Fake items lean on opinion and conflict words ("just", "even", "video", personal pronouns); real ones on attribution and
institutional language ("said", "told", "statement", weekdays). These are cues a classifier can learn, and also a reminder that
the model learns **style**, not truth. That's why the system adds live evidence on top.

## 4. Stylometric & sentiment profile""",
    """from verilens.models.meta import signal_frame
s = full.sample(20000, random_state=1)
sig = signal_frame(s.full_text.tolist(), s.title.fillna("").tolist()).assign(label=s.label.values, text_type=s.text_type.values)
cols = ["exclamation_rate", "all_caps_words", "attribution_rate", "first_second_person_rate", "loaded_language_rate",
        "intensifier_rate", "hedge_rate", "vader_compound", "flesch_reading_ease", "type_token_ratio"]
prof = sig[sig.text_type == "article"].groupby("label")[cols].mean().T.rename(columns={0: "fake", 1: "real"})
prof["fake/real"] = prof.fake / prof.real.replace(0, np.nan)
prof.round(3)""",
    """arts = sig[sig.text_type == "article"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, col, title in zip(axes, ["vader_compound", "attribution_rate", "loaded_language_rate"],
                          ["Sentiment (VADER compound)", "Attributions per sentence", "Loaded words per 100 words"]):
    hi = arts[col].quantile(0.99); lo = arts[col].quantile(0.01)
    bins = np.linspace(lo, hi, 40)
    for lbl, color, name in ((1, REAL, "real"), (0, FAKE, "fake")):
        ax.hist(arts.loc[arts.label == lbl, col].clip(lo, hi), bins=bins, histtype="step", lw=2, color=color, label=name, density=True)
    ax.set_title(title, fontsize=10); ax.set_yticks([])
axes[0].legend(); fig.tight_layout(); viz.save(fig, "eda_style"); plt.show()""",
    """md:Fake articles are on average **more negative**, use **fewer attributions** ("said", "according to") and
**more loaded language**. These feed the meta-model and appear as human-readable reasons in the extension.

## 5. Leakage audit: why the original 95% was inflated""",
    """m = read_metrics().get("classical", {}).get("leakage_demo", {})
print(json.dumps(report["leak_marker_rate_before"], indent=1), "-> after scrub:", report["leak_marker_rate_after"])
vals = {"Rule: contains “(Reuters)”": m.get("rule_reuters_dateline_accuracy"),
        "SVM on raw text": m.get("svm_cv_accuracy_unscrubbed"), "SVM on scrubbed text": m.get("svm_cv_accuracy_scrubbed")}
fig, ax = plt.subplots(figsize=(7, 2.6))
bars = ax.barh(list(vals)[::-1], list(vals.values())[::-1], color=[REAL, REAL, viz.SERIES[2]][::-1], height=0.55)
viz.hbar_labels(ax, bars); ax.set_xlim(0.5, 1.02); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_title("ISOT/WELFake sample: accuracy from publisher artefacts alone"); viz.save(fig, "eda_leakage"); plt.show()""",
    """md:A one-line rule (*does the text contain "(Reuters)"?*) scores ~88% on the raw ISOT/WELFake articles. Most of what
a model learns on raw ISOT is **who published it**, not whether it's true. After scrubbing, these markers appear in <0.1% of documents.
The in-domain SVM score barely moves (topic and style still separate this corpus), which is why the
**cross-dataset** and **fresh holdout** evaluations in notebook 03 are the numbers that matter.

## 6. The fresh 2025-26 holdout""",
    """print(hold.groupby(["source_dataset", "label"]).size())
print("\\nTop fact-check publishers:"); print(hold[hold.source_dataset == "claimreview_fresh"].domain.value_counts().head(10))
hold.sample(8, random_state=3)[["source_dataset", "label_raw", "date", "full_text"]].assign(full_text=lambda d: d.full_text.str.slice(0, 110))""",
    """md:Fact-checkers mostly check claims that turn out false, so the ClaimReview holdout is ~99% *false/misleading*.
It measures **recall on brand-new false claims** (topics the models have never seen). The RSS set measures accuracy on
today's articles, labelled by source reputation (distant supervision).""",
]

SIGNALS = [
    """md:# 02 · Signals: sentiment, emotion, subjectivity, political lean, AI-generated text

The brain's "senses". Transformer signals are computed on a balanced sample of articles (they're too slow for 100k docs);
the AI-text detector is benchmarked on modern LLM-written news in `scripts/train_ai_detector.py`.""",
    SETUP,
    """from verilens.features.affect import AffectModels
test = load_split("test")
arts = test[test.text_type == "article"]
sample = pd.concat([arts[arts.label == l].sample(250, random_state=0) for l in (0, 1)])
am = AffectModels()
raw = am.analyze(sample.full_text.tolist(), batch_size=16)
rows = []
for r in raw:
    d = {}
    for k, v in r.get("emotion", {}).items(): d[f"emo_{k}"] = v
    for k, v in r.get("sentiment", {}).items(): d[f"sent_{k}"] = v
    for k, v in (r.get("lean") or {}).items(): d[f"lean_{k}"] = v
    d["subjective"] = r.get("subjectivity", {}).get("subjective")
    rows.append(d)
aff = pd.DataFrame(rows).assign(label=sample.label.values)
aff.groupby("label").mean().T.rename(columns={0: "fake", 1: "real"}).round(3)""",
    """emo = [c for c in aff.columns if c.startswith("emo_")]
means = aff.groupby("label")[emo].mean()
x = np.arange(len(emo))
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(x - 0.2, means.loc[1], 0.38, color=REAL, label="real"); ax.bar(x + 0.2, means.loc[0], 0.38, color=FAKE, label="fake")
ax.set_xticks(x, [e[4:] for e in emo]); ax.set_ylabel("mean probability"); ax.set_title("Emotion profile (j-hartmann DistilRoBERTa)"); ax.legend()
viz.save(fig, "signals_emotion"); plt.show()""",
    """fig, axes = plt.subplots(1, 2, figsize=(9, 3))
sent = aff.groupby("label")[["sent_negative", "sent_neutral", "sent_positive"]].mean()
x = np.arange(3)
axes[0].bar(x - 0.2, sent.loc[1], 0.38, color=REAL, label="real"); axes[0].bar(x + 0.2, sent.loc[0], 0.38, color=FAKE, label="fake")
axes[0].set_xticks(x, ["negative", "neutral", "positive"]); axes[0].set_title("Sentiment (Twitter-RoBERTa)"); axes[0].legend()
lean = aff.groupby("label")[["lean_left", "lean_center", "lean_right"]].mean()
axes[1].bar(x - 0.2, lean.loc[1], 0.38, color=REAL); axes[1].bar(x + 0.2, lean.loc[0], 0.38, color=FAKE)
axes[1].set_xticks(x, ["left", "center", "right"]); axes[1].set_title("Political lean (politicalBiasBERT)")
fig.tight_layout(); viz.save(fig, "signals_sentiment_lean"); plt.show()""",
    """md:Political lean is shown to users as **context only**. Fake news in these corpora skews toward one side because of how
they were collected (2016-17 US politics), and using lean as a fake signal would just bake in that bias.

## Signal-label association (point-biserial correlation with *fake*)""",
    """from verilens.models.meta import signal_frame
sig = signal_frame(arts.full_text.sample(8000, random_state=2).tolist())
lab = arts.set_index(arts.index).label.sample(8000, random_state=2).values
corr = sig.assign(fake=1 - lab).corr()["fake"].drop("fake").sort_values()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.barh(corr.index, corr.values, color=[REAL if v < 0 else FAKE for v in corr.values], height=0.65)
ax.axvline(0, color=viz.TEXT_2, lw=1); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_title("Correlation of each signal with being fake (articles)"); ax.set_xlabel("← more typical of real   |   more typical of fake →")
viz.save(fig, "signals_correlation"); plt.show()""",
    """md:## AI-generated text detection
Benchmarked on human news vs. rewrites by GPT-4o, Llama-3, Qwen-2, Mistral, Gemma-2 and Yi (split by story), plus MAGE
GPT out-of-distribution sets including a **paraphrase attack**.""",
    """ai = read_metrics().get("ai_detector", {})
single = pd.DataFrame(ai.get("single_features", {})).T
fused = pd.DataFrame(ai.get("fused", {})).T
display(single.round(3)); display(fused.round(3))
pd.Series(ai.get("recall_by_generator@0.5", {})).sort_values().round(3).to_frame("recall@0.5")""",
    """if len(single):
    tbl = pd.concat([single, fused[["roc_auc"]].T.rename(index={"roc_auc": "fused (VeriLens)"})])
    cols = [c for c in tbl.columns]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(tbl)); w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(x + i * w - 0.4 + w / 2, tbl[c], w, color=viz.SERIES[i], label=c.replace("test_ood_set_", "MAGE ").replace("_", " "))
    ax.set_xticks(x, [i.replace("det_", "") for i in tbl.index], rotation=0); ax.set_ylim(0.3, 1.0); ax.axhline(0.5, color=viz.TEXT_2, lw=1, ls=":")
    ax.set_ylabel("ROC-AUC"); ax.set_title("AI-text detection ROC-AUC by detector and test set"); ax.legend(ncol=3, fontsize=8)
    viz.save(fig, "ai_detector_auc"); plt.show()""",
]

RESULTS = [
    """md:# 03 · Results

All models are trained on the same scrubbed, de-duplicated training split and evaluated three ways:

1. **In-domain test**: held-out rows from the same sources (stratified).
2. **Leave-one-dataset-out**: train without a source, test on it (how well it generalises to a new outlet or style).
3. **Fresh 2025-26 holdout**: brand-new fact-checked claims and today's articles, never seen in training.""",
    SETUP,
    """M = read_metrics()
rows = []
for name, r in M["classical"]["models"].items():
    rows.append((name, r["test"]))
if "bilstm" in M: rows.append(("bilstm", M["bilstm"]["test"]))
if "transformer" in M: rows.append((f"transformer ({M['transformer']['base_model']})", M["transformer"]["test"]))
if "meta" in M:
    for k, v in M["meta"]["variants"].items(): rows.append((k.replace("meta_", "brain: "), v["test"]))
rows.append(("original project config (PAC, 4k tf-idf)", M["classical"]["legacy_original_config_pac"]))
tbl = pd.DataFrame({n: {k: t.get(k) for k in ("accuracy", "f1_macro", "precision_fake", "recall_fake", "roc_auc", "ece")} for n, t in rows}).T
tbl.sort_values("f1_macro", ascending=False).round(4)""",
    """t = tbl.sort_values("f1_macro")
fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 0.8))
colors = [viz.SERIES[2] if i.startswith("brain") else (REAL if "transformer" in i else "#9aa3ad") for i in t.index]
bars = ax.barh(t.index, t.f1_macro, color=colors, height=0.6)
viz.hbar_labels(ax, bars); ax.set_xlim(max(0.5, t.f1_macro.min() - 0.05), 1.0); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.set_title("Macro-F1 on the in-domain test split"); viz.save(fig, "results_model_f1"); plt.show()""",
    """md:## Per source & per text type""",
    """def by(section, key="test_by_source"):
    return {k: v["f1_macro"] for k, v in section.get(key, {}).items()}
src = pd.DataFrame({"linear_svm": by(M["classical"]["models"]["linear_svm"]),
                    **({"transformer": by(M["transformer"])} if "transformer" in M else {}),
                    **({"brain": by(M["meta"]["variants"][M["meta"]["selected"]])} if "meta" in M else {})})
fig, ax = plt.subplots(figsize=(6.5, 3))
im = ax.imshow(src.values, cmap=viz.BLUES, vmin=0.5, vmax=1, aspect="auto")
ax.set_xticks(range(src.shape[1]), src.columns); ax.set_yticks(range(src.shape[0]), src.index); ax.grid(False)
for i in range(src.shape[0]):
    for j in range(src.shape[1]):
        v = src.values[i, j]; ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9, color="white" if v > 0.82 else viz.TEXT)
ax.set_title("Macro-F1 by source"); fig.colorbar(im, ax=ax, shrink=0.8); viz.save(fig, "results_by_source"); plt.show()
src.round(4)""",
    """md:Articles are close to solved in-domain. **Short political claims (LIAR2) remain hard for any text-only model**
(~0.65-0.70 F1, in line with the published LIAR literature). That's the main reason VeriLens checks claims against
fact-checkers and the live web instead of trusting the classifier alone.

## Generalisation: leave-one-dataset-out""",
    """lodo = pd.DataFrame(M["classical"]["leave_one_dataset_out_svm"]).T[["accuracy", "f1_macro", "roc_auc"]]
ind = pd.Series(by(M["classical"]["models"]["linear_svm"]))
lodo["in_domain_f1"] = ind.reindex(lodo.index)
fig, ax = plt.subplots(figsize=(7, 3)); x = np.arange(len(lodo))
b1 = ax.bar(x - 0.2, lodo.in_domain_f1, 0.38, color=REAL, label="in-domain (source seen in training)")
b2 = ax.bar(x + 0.2, lodo.f1_macro, 0.38, color=FAKE, label="source held out entirely")
viz.bar_labels(ax, list(b1) + list(b2), "{:.2f}"); ax.set_xticks(x, lodo.index); ax.set_ylim(0, 1.08)
ax.set_title("Linear SVM macro-F1: seen vs. unseen source"); ax.legend(loc="lower left", fontsize=8); viz.save(fig, "results_lodo"); plt.show()
lodo.round(3)""",
    """md:Performance collapses when a whole source is unseen. Fake-news style is **dataset-specific**, as reported in the
cross-dataset literature. Any single-dataset "99% accuracy" claim should be read with this in mind.

## Fresh 2025-26 holdout""",
    """def hold_rows(section, name):
    out = {}
    for src_name, r in section.get("holdout_by_source", {}).items():
        out[(name, src_name)] = {"n": r["n"], "accuracy": r["accuracy"], "recall_fake": r["recall_fake"], "f1_macro": r["f1_macro"]}
    return out
H = {}
H.update(hold_rows(M["classical"]["models"]["linear_svm"], "linear_svm"))
if "transformer" in M: H.update(hold_rows(M["transformer"], "transformer"))
if "meta" in M: H.update(hold_rows(M["meta"]["variants"][M["meta"]["selected"]], "brain (content only)"))
pd.DataFrame(H).T.round(3)""",
    """md:On brand-new fact-checked claims, content-only models catch only part of the false claims. Recent misinformation
is short, multilingual-origin and topic-shifted. The verifier results below show what the evidence layer adds.

## Live verification (evidence layer)""",
    """ver = M.get("verifier")
if ver:
    display(pd.DataFrame(ver["summary"]).T.round(3))
    print(json.dumps({k: v for k, v in ver.items() if k not in ("summary", "examples")}, indent=1)[:1500])
else:
    print("run scripts/evaluate_verifier.py to populate")""",
    """md:## ROC, calibration and confusion matrix (test split)""",
    """from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
test = load_split("test")
preds = test[["id", "label"]]
for f in ["preds_classical_test", "preds_transformer_test", "preds_meta_test"]:
    p = PROCESSED_DIR / f"{f}.parquet"
    if p.exists(): preds = preds.merge(pd.read_parquet(p), on="id", how="left")
curves = [(c, n) for c, n in (("p_linear_svm", "Linear SVM"), ("p_transformer", "Transformer"), ("p_meta", "Brain (meta)")) if c in preds]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for i, (c, n) in enumerate(curves):
    fpr, tpr, _ = roc_curve(1 - preds.label, 1 - preds[c]); axes[0].plot(fpr, tpr, color=viz.SERIES[i], label=n)
    pt, pp = calibration_curve(preds.label, preds[c], n_bins=12); axes[1].plot(pp, pt, marker="o", ms=4, color=viz.SERIES[i], label=n)
axes[0].plot([0, 1], [0, 1], color=viz.GRID, lw=1); axes[0].set_xlabel("false-positive rate"); axes[0].set_ylabel("fake recall"); axes[0].set_title("ROC (fake = positive)"); axes[0].legend()
axes[1].plot([0, 1], [0, 1], color=viz.GRID, lw=1); axes[1].set_xlabel("predicted P(real)"); axes[1].set_ylabel("observed real rate"); axes[1].set_title("Calibration")
best = curves[-1][0]
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(preds.label, preds[best] >= 0.5, labels=[0, 1])
axes[2].imshow(cm, cmap=viz.BLUES); axes[2].grid(False)
for (i, j), v in np.ndenumerate(cm): axes[2].text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() * 0.5 else viz.TEXT)
axes[2].set_xticks([0, 1], ["pred fake", "pred real"]); axes[2].set_yticks([0, 1], ["true fake", "true real"]); axes[2].set_title(f"Confusion: {curves[-1][1]}")
fig.tight_layout(); viz.save(fig, "results_roc_calibration"); plt.show()""",
    """md:## What the brain relies on (permutation importance, drop in test macro-F1)""",
    """if "meta" in M:
    imp = pd.Series(M["meta"]["feature_importance"]).head(15)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5)); ax.barh(imp.index, imp.values, color=REAL, height=0.6)
    ax.grid(axis="x"); ax.grid(axis="y", visible=False); ax.set_title("Meta-model feature importance (gain)")
    viz.save(fig, "results_meta_importance"); plt.show()""",
]


def main():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in (("01_eda", EDA), ("02_signals", SIGNALS), ("03_results", RESULTS)):
        nbf.write(nb(cells), NB_DIR / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    main()
