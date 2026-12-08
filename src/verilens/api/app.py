"""VeriLens REST API.

    uvicorn verilens.api.app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health          liveness + whether models are warm
    GET  /meta            model versions and headline metrics
    POST /analyze         fast verdict (models + signals, no web)            ~0.3-1 s
    POST /verify          full verdict (+ fact-checks + live web evidence)   ~3-8 s
    POST /analyze/batch   lightweight verdicts for many social-media posts
"""

from __future__ import annotations

import asyncio
import faulthandler
import logging
import signal
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from verilens import __version__
from verilens.api.schemas import AnalyzeRequest, BatchRequest, BatchResult
from verilens.models.evaluate import read_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("verilens.api")

STATE: dict = {"brain": None, "ready": False, "error": None, "started": time.time()}
RATE_LIMIT = 90  # requests per minute per client
_hits: dict[str, deque] = defaultdict(deque)


def _load_brain():
    try:
        from verilens.brain import Brain

        brain = Brain()
        STATE["brain"] = brain
        brain.warmup()
        STATE["ready"] = True
    except Exception as e:  # noqa: BLE001
        log.exception("brain failed to load")
        STATE["error"] = str(e)


@asynccontextmanager
async def lifespan(_: FastAPI):
    threading.Thread(target=_load_brain, daemon=True).start()  # serve /health immediately
    yield


# `kill -USR1 <pid>` prints every thread's Python stack to stderr (diagnosing hangs)
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True)

app = FastAPI(title="VeriLens API", version=__version__, lifespan=lifespan,
              description="Real-time misinformation detection with live evidence verification.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.method == "POST":
        ip = request.client.host if request.client else "?"
        q, now = _hits[ip], time.time()
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            from fastapi.responses import JSONResponse

            return JSONResponse({"detail": "rate limit exceeded"}, status_code=429)
        q.append(now)
    return await call_next(request)


async def _brain():
    for _ in range(600):  # wait up to 60 s for warm-up
        if STATE["brain"] is not None and STATE["ready"]:
            return STATE["brain"]
        if STATE["error"]:
            raise HTTPException(503, f"model loading failed: {STATE['error']}")
        await asyncio.sleep(0.1)
    raise HTTPException(503, "models are still loading, retry shortly")


@app.get("/")
def root():
    return {"name": "VeriLens", "version": __version__, "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "ready": STATE["ready"], "error": STATE["error"],
            "uptime_s": int(time.time() - STATE["started"])}


@app.get("/meta")
def meta():
    m = read_metrics()
    summary = {}
    for section in ("classical", "transformer", "meta"):
        if section not in m:
            continue
        if section == "classical":
            summary["linear_svm_test"] = m[section]["models"]["linear_svm"]["test"]
        elif section == "transformer":
            summary["transformer_test"] = m[section]["test"]
            summary["transformer_base"] = m[section]["base_model"]
        else:
            summary["meta_test"] = m[section]["variants"][m[section]["selected"]]["test"]
    from verilens.verify import llm_judge

    return {"version": __version__, "metrics": summary, "llm_judge_enabled": llm_judge.enabled()}


@app.post("/analyze")
async def analyze(req: AnalyzeRequest):
    brain = await _brain()
    return await asyncio.to_thread(brain.analyze, req.text, req.title, req.url, req.explain)


@app.post("/verify")
async def verify(req: AnalyzeRequest):
    brain = await _brain()
    return await brain.verify(req.text, req.title, req.url)


@app.post("/analyze/batch", response_model=list[BatchResult])
async def analyze_batch(req: BatchRequest):
    """Fast path for feeds: content model + stylometry only (no transformer signals, no web)."""
    brain = await _brain()

    def run():
        from verilens.features.stylometry import clickbait_score, manipulation_score
        from verilens.verify.credibility import lookup
        from verilens.verify.fusion import fuse

        preds = brain.content.predict([i.text for i in req.items])
        out = []
        for item, p in zip(req.items, preds, strict=True):
            sig = {"clickbait": clickbait_score(p["style"]), "manipulation": manipulation_score(p["style"])}
            page = asdict(lookup(item.url)) if item.url else None
            v = fuse({"p_fake": p["p_fake"]}, sig, None, page, text_type=p["text_type"])
            out.append(BatchResult(id=item.id, verdict=v.verdict, headline=v.headline,
                                   credibility_score=v.credibility_score, p_fake=p["p_fake"], flags=v.flags))
        return out

    return await asyncio.to_thread(run)
