# VeriLens results

_Generated from `reports/metrics.json` by `scripts/write_results.py`._

## 1. Content models: in-domain test split

| Model | Accuracy | Macro-F1 | Fake precision | Fake recall | ROC-AUC | ECE | Fresh false claims caught* |
|---|---|---|---|---|---|---|---|
| passive aggressive | 85.5% | 0.852 | 0.841 | 0.823 | 0.933 | 0.012 | 67.9% |
| logistic regression | 85.3% | 0.851 | 0.836 | 0.825 | 0.935 | 0.013 | 68.6% |
| linear svm | 85.6% | 0.853 | 0.839 | 0.827 | 0.935 | 0.011 | 68.7% |
| complement nb | 80.5% | 0.802 | 0.769 | 0.788 | 0.893 | 0.058 | 53.5% |
| BiLSTM | 84.6% | 0.843 | 0.827 | 0.819 | 0.935 | 0.034 | 65.6% |
| distilroberta-base (fine-tuned) | 89.5% | 0.894 | 0.869 | 0.895 | 0.970 | 0.042 | 82.6% |
| **VeriLens brain (stacked meta-model)** | 90.2% | 0.899 | 0.899 | 0.871 | 0.972 | 0.006 | 80.0% |
| original v1 configuration (PAC, 4k TF-IDF features) | 79.7% | 0.793 | 0.776 | 0.752 | 0.885 | 0.025 | – |

*Recall on 5,181 claims fact-checked as false/misleading in 2025-26 (content model only, no web evidence).

Linear SVM 5-fold CV accuracy: **85.0% ± 0.30%**.

## 2. By source and text type (Linear SVM / brain)

| Slice | n | SVM accuracy | SVM macro-F1 | Brain accuracy | Brain macro-F1 |
|---|---|---|---|---|---|
| fakenewsnet | 3121 | 83.1% | 0.764 | 86.2% | 0.792 |
| isot | 5816 | 96.9% | 0.969 | 99.9% | 0.999 |
| liar | 91 | 68.1% | 0.677 | 72.5% | 0.725 |
| liar2 | 3435 | 65.4% | 0.648 | 69.2% | 0.686 |
| welfake | 3579 | 89.1% | 0.890 | 98.4% | 0.983 |
| article | 8919 | 94.1% | 0.939 | 99.4% | 0.994 |
| claim | 7123 | 75.0% | 0.745 | 78.6% | 0.781 |

### 95% ceiling check

Every training script flags any model, or any test slice with n ≥ 200, above 95% accuracy as a possible leak or overfit. **Overall test accuracy is below 95% for every model.** Slices above the ceiling:

* **isot**: Linear SVM 96.9%, DistilRoBERTa 99.7%, BiLSTM 96.5%, Brain 99.9%
* **welfake**: DistilRoBERTa 98.3%, Brain 98.4%
* **article**: DistilRoBERTa 99.2%, Brain 99.4%

Why we think this is dataset style, not memorisation or leakage:

* The test split is untouched, exact- and near-duplicate-free across splits, and scrubbed of datelines, bylines, publisher names and share/follow boilerplate (section 4).
* The train-validation gap is small for the models that score highest (see training details).
* ISOT's real class is all Reuters wire copy and its fake class is partisan blogs; WELFake is similar. House style separates them, but it does not transfer. When a source is left out of training, the SVM reaches only 73.2% on ISOT and 58.6% on WELFake (section 3).
* On short claims (LIAR2), the realistic case for social posts, the same models are at 65-70%. That is why live evidence, not the classifier, decides the verdict.

## 3. Generalisation: leave-one-dataset-out (Linear SVM)

| Held-out source | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|
| isot | 73.2% | 0.714 | 0.828 |
| welfake | 58.6% | 0.577 | 0.715 |
| liar2 | 49.1% | 0.472 | 0.555 |
| fakenewsnet | 30.8% | 0.297 | 0.565 |

Style-based detection does not transfer well to unseen outlets or genres (e.g. celebrity-gossip headlines in FakeNewsNet look 'fake' to a model trained on political news). This is the main motivation for the evidence-based verification layer.

## 4. Leakage audit (ISOT/WELFake sample, 5-fold CV)

* Rule *contains "(Reuters)"* alone: **88.0%** accuracy
* SVM on raw text: 94.6% · on scrubbed text: 93.4%

## 5. AI-generated text detection

ROC-AUC per detector:

| Detector | MAGE mixed domains (held-out) | MAGE unseen GPT (OOD) | MAGE paraphrased (OOD attack) | LLM news rewrites* |
|---|---|---|---|---|
| det_fakespot | 0.923 | 0.991 | 0.913 | 1.000 |
| det_tabularis | 0.968 | 0.967 | 0.858 | 0.998 |
| log_ppl | 0.751 | 0.796 | 0.505 | 0.825 |
| burstiness | 0.514 | 0.595 | 0.617 | 0.853 |
| token_nll_std | 0.857 | 0.787 | 0.544 | 0.943 |
| **VeriLens fused** | **0.959** | **0.977** | **0.873** | **0.993** |

At the deployed warning threshold (0.59, chosen for at most 5% of human text flagged on training folds):

| Set | Accuracy @0.5 | AI caught @threshold | Human wrongly flagged @threshold |
|---|---|---|---|
| MAGE mixed domains (held-out) | 90.0% | 85.0% | 4.6% |
| MAGE unseen GPT (OOD) | 91.8% | 93.7% | 6.7% |
| MAGE paraphrased (OOD attack) | 77.0% | 60.7% | 6.7% |
| LLM news rewrites* | 99.3% | 98.6% | 0.0% |

*Near-perfect for every detector, likely because the pretrained detectors were trained on similar rewrites: not used as a headline number. AI detection is shown only as a warning flag, never as the verdict.

## 6. Live verification on fresh claims (n = 80, real web searches)

| Mode | False claims caught | True claims confirmed | True claims wrongly flagged | False claims wrongly confirmed | Decided (not 'Unverified') | Accuracy when decided |
|---|---|---|---|---|---|---|
| content only | 35.0% | 0.0% | 2.5% | 0.0% | 18.8% | 93.3% |
| factcheck lookup | 100.0% | 0.0% | 2.5% | 0.0% | 51.2% | 97.6% |
| web only | 35.0% | 70.0% | 0.0% | 10.0% | 57.5% | 91.3% |
| deployed | 100.0% | 70.0% | 0.0% | 0.0% | 85.0% | 100.0% |

False claims: 2025-26 claims rated false by fact-checkers. True claims: headlines published by trusted outlets in the last days (the publishing outlet itself is excluded from the evidence). *web only* removes every fact-checker source, so it measures pure corroboration/refutation from news coverage. *factcheck lookup* and *deployed* are **optimistic for false claims**: the false claims come from the same ClaimReview feed the offline index is built from, so the lookup finds them. That is the real situation for viral claims that have already been checked, but not for a brand-new rumour. For a never-checked claim, expect something close to the *web only* row.

End-to-end examples against the running API (true headline, debunked claim, satire, AI-written story): [SMOKE_TESTS.md](SMOKE_TESTS.md).

## 7. Training details

* Transformer: `distilroberta-base`, max_len 256 (head+tail), 50,000 training rows, up to 3 epochs on Apple M1 (MPS) with early stopping on validation F1 (2 epochs run, best = epoch 0; train-val gap 2.1 pts), 208.8 min. Batched inference 36.7 ms/doc.
* Meta-model: gradient-boosted trees (scikit-learn HistGradientBoosting) on validation-split base-model probabilities + 26 signals, isotonic calibration.
