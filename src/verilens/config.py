"""Central paths and settings. Everything is overridable through environment variables / .env."""

from __future__ import annotations

import functools
import os
import threading
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(os.getenv("VERILENS_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("VERILENS_MODELS_DIR", ROOT / "models"))
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIGS_DIR = ROOT / "configs"
CACHE_DIR = Path(os.getenv("VERILENS_CACHE_DIR", ROOT / ".cache"))

SEED = 42

# Optional free-tier keys (the system works without any of them)
FACTCHECK_API_KEY = os.getenv("FACTCHECK_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Runtime switches
ENABLE_TRANSFORMERS = os.getenv("VERILENS_ENABLE_TRANSFORMERS", "1") == "1"
ENABLE_WEB_VERIFY = os.getenv("VERILENS_ENABLE_WEB_VERIFY", "1") == "1"
HTTP_TIMEOUT = float(os.getenv("VERILENS_HTTP_TIMEOUT", "6"))
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def device() -> str:
    """Best available torch device."""
    forced = os.getenv("VERILENS_DEVICE")
    if forced:
        return forced
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# One lock for every torch forward pass. Apple MPS (and CUDA streams shared across threads) is not
# thread-safe: concurrent requests from the extension deadlocked the server inside MPS copies.
# Re-entrant so a guarded function may call another guarded one.
GPU_LOCK = threading.RLock()


def gpu_exclusive(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with GPU_LOCK:
            return fn(*args, **kwargs)

    return wrapper
