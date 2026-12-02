# VeriLens API — CPU image (works on Hugging Face Spaces, Render, Fly.io, any Docker host)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/hf VERILENS_CACHE_DIR=/app/.cache/verilens VERILENS_DEVICE=cpu PORT=7860
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY requirements.txt .
RUN pip install -r requirements.txt && python -m spacy download en_core_web_sm || true

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts/download_models.py ./scripts/
RUN pip install --no-deps -e .

# trained artefacts: either baked in at build time (models/ present in context) or fetched on start
COPY models ./models
RUN python scripts/download_models.py --if-missing && python -c "from verilens.brain import Brain; Brain().warmup()" || true

RUN useradd -m app && chown -R app /app
USER app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn verilens.api.app:app --host 0.0.0.0 --port ${PORT}"]
