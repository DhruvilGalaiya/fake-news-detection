PY ?= .venv/bin/python
export PYTHONPATH := src

.PHONY: setup data dataset factcheck train-classical train-lstm train-transformer train-ai train-meta train eval-verifier notebooks serve test lint extension-zip

setup:            ## create venv + install everything
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -r requirements-dev.txt && .venv/bin/pip install -e .
	$(PY) -m spacy download en_core_web_sm || true

data:             ## Phase 1 - download / crawl all sources
	$(PY) scripts/acquire_data.py

dataset:          ## Phase 2 - unify, scrub leakage, dedupe, split
	$(PY) scripts/build_dataset.py

factcheck:        ## refresh offline fact-check index from the latest ClaimReview feed
	$(PY) scripts/build_factcheck_index.py --refresh

train-classical:
	$(PY) scripts/train_classical.py
train-lstm:
	$(PY) scripts/train_lstm.py
train-transformer:
	$(PY) scripts/train_transformer.py
train-ai:
	$(PY) scripts/train_ai_detector.py
train-meta:
	$(PY) scripts/train_meta.py

train: train-classical train-lstm train-transformer train-ai train-meta   ## Phase 3-4 - every model

eval-verifier:    ## live-evidence evaluation on fresh claims (uses the internet)
	$(PY) scripts/evaluate_verifier.py --n 40

notebooks:        ## regenerate + execute analysis notebooks
	$(PY) scripts/make_notebooks.py
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 notebooks/*.ipynb

serve:            ## run the API on http://127.0.0.1:8000
	VERILENS_DEVICE=$${VERILENS_DEVICE:-cpu} $(PY) -m uvicorn verilens.api.app:app --host 127.0.0.1 --port 8000

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src scripts tests

extension-zip:    ## package the Chrome extension for the Web Store
	cd extension && zip -r ../verilens-extension.zip . -x "*.DS_Store"
