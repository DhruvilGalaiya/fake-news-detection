# VeriLens: real-time fake news and AI-content detection

**VeriLens checks the news you read *while you read it*.** A Chrome extension pulls the article (or the social posts) off your screen. A local or hosted API runs it through classical ML, a fine-tuned transformer, sentiment / emotion / bias / AI-text analysis and, most importantly, **live verification against professional fact-checks and trusted outlets**. You get a verdict like:

> **✓ Verified — corroborated by Reuters, AP News, BBC** · credibility 91/100
> **✗ False — PolitiFact rated a matching claim "Pants on Fire"** · credibility 6/100

This is v2 of our PBL project *"Bridging the Gap in Information Verification: A Real-Time Fake News Detection System"*, rebuilt end-to-end. Evaluation is honest, the extension works, and the "brain" weighs real evidence above stylistic guesses.

![VeriLens on a live BBC article: the badge turns to "Verified" and the panel lists the corroborating outlets](reports/figures/verilens_demo.gif)

*Live on a BBC article: verified against The New York Times, The Guardian, CNN and NBC News. Satire sites such as The Onion get a "Satire" verdict; end-to-end examples are in [reports/SMOKE_TESTS.md](reports/SMOKE_TESTS.md).*

<!-- RESULTS_START -->
## Results at a glance

| Model | Test accuracy | Macro-F1 | ROC-AUC | Fresh 2025-26 false claims caught (no web) |
|---|---|---|---|---|
| passive aggressive | 85.5% | 0.852 | 0.933 | 67.9% |
| logistic regression | 85.3% | 0.851 | 0.935 | 68.6% |
| linear svm | 85.6% | 0.853 | 0.935 | 68.7% |
| complement nb | 80.5% | 0.802 | 0.893 | 53.5% |
| BiLSTM | 84.6% | 0.843 | 0.935 | 65.6% |
| distilroberta-base (fine-tuned) | 89.5% | 0.894 | 0.970 | 82.6% |
| **VeriLens brain (stacked meta-model)** | 90.2% | 0.899 | 0.972 | 80.0% |

**With live verification** (fresh claims, real web searches): 100.0% of fresh 2025-26 false claims flagged and 70.0% of today's true headlines confirmed, with 0.0% of true headlines wrongly flagged. Using news coverage alone (no fact-checkers): 35.0% caught / 70.0% confirmed, which is the better guide for brand-new claims. The deployed false-claim figure is optimistic because those claims are already in the offline fact-check index.

Test = stratified held-out split of the merged, de-duplicated, leakage-scrubbed corpus (articles **and** short claims, which is why accuracy is below the 95-99% often quoted for ISOT alone). Full tables (per source, leave-one-dataset-out, leakage audit, AI-text detection, live verification): [reports/RESULTS.md](reports/RESULTS.md).

![model comparison](reports/figures/results_model_f1.png)
<!-- RESULTS_END -->

---

## Why v2 is different from a typical fake-news classifier

| | Typical project (and our v1) | VeriLens v2 |
|---|---|---|
| Data | ISOT/Kaggle only, often double-counted | ISOT + WELFake + LIAR2 + FakeNewsNet, **67k duplicates removed**, plus a **fresh 2025-26 holdout** (5,181 new fact-checks + live RSS) |
| Leakage | "(Reuters)" datelines left in → inflated 95-99% | Publisher artefacts scrubbed, leakage measured (a one-line rule alone scores 88%) |
| Evaluation | One random split | In-domain **+ leave-one-dataset-out + fresh holdout + live-web evaluation** |
| Models | TF-IDF + SVM | PAC / LogReg / SVM / NB, BiLSTM, fine-tuned DistilRoBERTa, **stacked gradient-boosting meta-model** (calibrated) |
| Signals | – | Sentiment, 7-class emotion, subjectivity, political lean, clickbait, manipulative language, **AI-generated-text detection** |
| Truth | Style only | **Fact-check lookup (54k ClaimReviews) + live web evidence + NLI stance + source credibility** |
| Extension | Didn't run | MV3: auto-scan, in-page badge, sentence highlights, side-panel report, social-feed chips, right-click verify |

## How the brain decides

```mermaid
flowchart LR
    A[Page / post / selection] --> B[Readability extraction<br/>Chrome extension]
    B --> C{VeriLens API}
    C --> D[Content models<br/>TF-IDF SVM · DistilRoBERTa]
    C --> E[Signals<br/>sentiment · emotion · subjectivity<br/>lean · clickbait · manipulation]
    C --> F[AI-text detector<br/>2 detectors + GPT-2 perplexity → fused]
    D & E --> G[Stacked meta-model<br/>gradient boosting, isotonic-calibrated]
    C --> H[Claim extraction<br/>spaCy NER + check-worthiness]
    H --> I[Fact-check index<br/>54k ClaimReviews, MiniLM]
    H --> J[Live search<br/>Google News RSS · DuckDuckGo · Wikipedia<br/>optional: Fact Check API, GDELT]
    J --> K[Fetch + best passage<br/>+ embedded ClaimReview ratings]
    I & K --> L[NLI stance<br/>DeBERTa-v3 MNLI/FEVER/ANLI]
    L --> M[Source credibility tiers]
    G & F & M --> N[Verdict fusion]
    N --> O[Verdict · confidence · reasons · evidence links · flags]
```

**Order of authority** (`src/verilens/verify/fusion.py`):

1. Known satire outlet → **Satire**
2. A professional fact-check of the same claim → **False / Misleading / Verified**
3. Trusted outlets contradict it (NLI) → **False / Likely false**
4. Two or more independent trusted outlets corroborate it → **Verified** (one → **Likely true**)
5. No usable evidence → calibrated content model plus source reputation → **Likely false / Likely true / Unverified**

Warning flags (AI-generated, clickbait, manipulative or emotional framing, opinion, low-credibility source) are shown alongside the verdict, but they never decide truth on their own. An optional free-tier LLM judge (Groq or Gemini) can weigh in when the evidence is ambiguous. It never overrides a fact-check.

## Quick start

```bash
git clone https://github.com/DhruvilGalaiya/fake-news-detection.git && cd fake-news-detection
make setup                         # venv + deps + spaCy model
python scripts/download_models.py  # trained models from the GitHub release (or `make data dataset train`)
make serve                         # API on http://127.0.0.1:8000  (docs at /docs); runs on CPU by default
```

**Chrome extension:** open `chrome://extensions` → enable *Developer mode* → **Load unpacked** → select the `extension/` folder. Open any news article.

- **Auto-scan:** article pages are detected (JSON-LD / og:type / `<article>`) and checked automatically. A floating badge shows the quick model verdict first (about 5–15 s on a laptop CPU), then updates once the web evidence arrives (another 10–40 s).
- **Side panel:** click *Full report* for the gauge, reasons, claims checked, evidence cards with links and stance, signal meters, and the model's top words.
- **Social feeds:** X/Twitter, Reddit, Facebook, LinkedIn, Bluesky and Threads posts get an inline chip as they scroll into view. Click a chip to run the full verification.
- **Anything else:** select text → right-click → *Verify with VeriLens*, or paste a claim into the side panel.
- **Settings:** backend URL (local or hosted), toggles, and a list of sites to skip.

Docker: `docker compose up --build` (API on port 8000).

**Troubleshooting**

- *"Backend timed out" or a badge stuck on "Analyzing"*: make sure `make serve` is running and open the VeriLens popup once (it should say **online**). Chrome's Local Network Access protection may ask to allow the extension to reach `127.0.0.1`; backend requests go through an offscreen extension page so that permission applies.
- *Slow on a Mac*: the server uses the CPU by default because Chrome competes for the Apple GPU. `VERILENS_DEVICE=mps make serve` uses the GPU when it is otherwise idle.
- *After pulling new code*: click reload on VeriLens in `chrome://extensions`.

### API

```bash
curl -s localhost:8000/verify -H 'content-type: application/json' \
  -d '{"text": "NASA confirms the Moon will be painted red in 2027.", "url": ""}' | jq '.verdict, .reasons, .evidence[0]'
```

| Endpoint | What it does | Typical latency (M1, warm) |
|---|---|---|
| `POST /analyze` | models + signals, no web | 0.3–1 s |
| `POST /verify` | + fact-check lookup + live evidence + NLI + fusion | 3–8 s |
| `POST /analyze/batch` | up to 40 short posts (feeds) | ~50 ms/post |
| `GET /health`, `GET /meta` | status, model versions, metrics | – |

Optional keys in `.env` (see `.env.example`): `FACTCHECK_API_KEY` (Google Fact Check Tools, free), `GROQ_API_KEY` or `GEMINI_API_KEY` (free-tier LLM judge). Everything works without them.

## Reproduce the full pipeline

```bash
make data          # Phase 1: download ISOT/LIAR (local), WELFake, LIAR2, FakeNewsNet, AI-text corpora, ClaimReview feed, RSS crawl
make dataset       # Phase 2: unify → scrub leakage → exact + MinHash de-dup → stratified splits + fresh holdout
make train         # Phase 3-4: classical, BiLSTM, DistilRoBERTa, AI-detector fuser, meta-model
make factcheck     # refresh the offline fact-check index (run daily to stay current)
make eval-verifier # live-web evaluation on fresh claims
make notebooks     # EDA / signals / results notebooks (executed, figures → reports/figures)
make test          # 30 tests: leakage scrub, claims, credibility, fusion rules, search parsing, API contract
```

## Project structure

```
src/verilens/
  data/        sources (local, remote, fresh), leakage scrubber, dataset builder
  features/    cleaning, stylometry, sentiment/emotion/subjectivity/lean, AI-text detector
  models/      classical TF-IDF models, transformer, stacked meta-model, metrics
  verify/      claims, search, ranking/fetching, NLI, credibility, fact-check index, LLM judge, fusion
  brain.py     orchestration (fast path + verified path, caching)
  api/         FastAPI app
scripts/       acquire_data, build_dataset, train_*, evaluate_verifier, build_factcheck_index, make_notebooks
notebooks/     01_eda, 02_signals, 03_results (executed)
extension/     Chrome MV3 extension (no build step)
configs/       trusted_domains.yaml (credibility tiers)
reports/       metrics.json, RESULTS.md, MODEL_CARD.md, figures/
```

## Limitations

- **Style is not truth.** Text classifiers learn how misinformation *tends to be written* in their training data. They drop sharply on unseen sources (see leave-one-dataset-out) and on short claims. VeriLens therefore lets evidence override them, and says "Unverified" rather than guessing.
- **Evidence coverage.** Free search sources rate-limit and miss paywalled or very new stories. Breaking news may be "Unverified" for the first hours.
- **AI-text detection is a hint.** Paraphrased or lightly edited LLM text is often missed, and some human writing is flagged. It's shown with that caveat and never decides the verdict.
- **Credibility tiers are opinions.** `configs/trusted_domains.yaml` is editable and should be reviewed for your region.
- **Speed.** On a laptop CPU a full check takes roughly 15–60 s, because it runs several transformer models and live web searches. A GPU or a hosted server is faster.
- English only for now.

## Credits

Original PBL team (Symbiosis Institute of Technology, Pune): Dhruvil Galaiya, Devansh Verma, Sammit Borekar, Saleem Aminu. Guides: Dr. Sheetal Kusal, Dr. Supriya Mahadevkar.
Datasets: ISOT (UVic), WELFake (Verma et al.), LIAR / LIAR2 (Wang; Xu & Kechadi), FakeNewsNet (Shu et al.), MAGE (Li et al.), gsingh1-py human-vs-LLM news, Google Data Commons ClaimReview feed. Models: DistilRoBERTa, DeBERTa-v3 NLI (Laurer et al.), Twitter-RoBERTa sentiment (Cardiff NLP), emotion DistilRoBERTa (Hartmann), politicalBiasBERT, Fakespot and tabularis AI-text detectors, all-MiniLM-L6-v2. Article extraction: Mozilla Readability (Apache-2.0).

MIT License.
