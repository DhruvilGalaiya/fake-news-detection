# Model card: VeriLens v2

## Intended use
Real-time assistance for **readers** deciding how much to trust a news article, social post or claim. VeriLens gives a verdict, its reasons and links to evidence, so the reader can check for themselves. It is **not** meant for automated moderation, censorship, or judging individuals.

## Components
| Component | Model | Trained on |
|---|---|---|
| Content classifier (fast) | TF-IDF word 1-2 + char 3-5 grams → calibrated Linear SVM | 74.9k scrubbed training docs (ISOT, WELFake, LIAR2/LIAR, FakeNewsNet) |
| Content classifier (deep) | DistilRoBERTa fine-tuned, head+tail 256 tokens | stratified subsample of the same training split |
| Meta-model ("brain", content half) | Gradient-boosted trees (HistGradientBoosting) over base probabilities + 26 stylometric/sentiment signals, isotonic calibration | validation split (blending) |
| AI-text likelihood | Fakespot RoBERTa + tabularis ModernBERT + GPT-2 perplexity/burstiness → logistic fuser | human vs. 6-LLM news rewrites (gsingh1-py), story-level split |
| Sentiment / emotion / subjectivity / lean | cardiffnlp Twitter-RoBERTa, j-hartmann emotion DistilRoBERTa, cffl subjectivity BERT, politicalBiasBERT | off-the-shelf (context signals only) |
| Stance | DeBERTa-v3-base MNLI+FEVER+ANLI | off-the-shelf |
| Retrieval relevance | all-MiniLM-L6-v2 | off-the-shelf |
| Fact-check memory | 54k English ClaimReview records (Google Data Commons feed), 2018-2026 | refreshed with `make factcheck` |

## Evaluation
See [RESULTS.md](RESULTS.md): in-domain test, leave-one-dataset-out, fresh 2025-26 holdout, AI-text benchmark, live-verification evaluation.

## Known limitations and biases
- **Dataset artefacts.** Training corpora are dominated by 2016-2018 US politics and celebrity gossip. Content-only predictions are weaker for other regions, topics and newer events. Cross-dataset accuracy is far below in-domain accuracy.
- **Short claims** (tweets, headlines) are hard for text-only models. The fusion layer shrinks their content scores toward "Unverified" unless evidence decides.
- **Political lean** correlates with the fake label in the training data because of how the data was collected. It is therefore shown as context only and is **not** an input to the verdict.
- **Source tiers** are a curated, editable list. They encode editorial judgements and may be incomplete outside the US/UK/India.
- **AI-text detection** misses paraphrased or edited LLM text and can flag non-native human writing. It only ever produces a warning flag.
- **Search coverage.** Free search endpoints can rate-limit or miss paywalled or very recent reporting. Evidence-free verdicts say so explicitly.

## Privacy
Page text goes only to the configured backend. Live verification sends short keyword queries derived from the extracted claim to public search endpoints (Google News RSS, DuckDuckGo, Wikipedia). Browsing history, cookies and identities are never sent. Results are cached locally for 6 hours.
