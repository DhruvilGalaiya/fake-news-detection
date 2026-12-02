"""API contract tests with a stub brain (no model downloads)."""

from fastapi.testclient import TestClient

from verilens.api import app as api


class StubContent:
    def predict(self, texts, titles=None, explain=False):
        return [{"p_fake": 0.8, "style": {"clickbait_hits": 0, "headline_caps_ratio": 0, "headline_exclaim": 0,
                                         "exclamation_rate": 0, "intensifier_rate": 0, "loaded_language_rate": 0,
                                         "conspiracy_terms": 0, "attribution_rate": 1},
                 "text_type": "article", "components": {}} for _ in texts]


class StubBrain:
    content = StubContent()

    def analyze(self, text, title="", url="", explain=True):
        return {"stage": "fast", "verdict": "UNVERIFIED", "credibility_score": 50, "text": text[:10]}

    async def verify(self, text, title="", url=""):
        return {"stage": "verified", "verdict": "VERIFIED", "credibility_score": 90}


def client():
    c = TestClient(api.app)
    api.STATE.update(brain=StubBrain(), ready=True, error=None)
    return c


def test_health_and_root():
    with client() as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/").json()["name"] == "VeriLens"


def test_analyze_and_verify():
    with client() as c:
        api.STATE.update(brain=StubBrain(), ready=True)
        r = c.post("/analyze", json={"text": "Some article text that is long enough."})
        assert r.status_code == 200 and r.json()["stage"] == "fast"
        r = c.post("/verify", json={"text": "Some article text that is long enough.", "url": "https://bbc.com/x"})
        assert r.json()["verdict"] == "VERIFIED"


def test_validation_rejects_short_text():
    with client() as c:
        assert c.post("/analyze", json={"text": "short"}).status_code == 422


def test_batch():
    with client() as c:
        api.STATE.update(brain=StubBrain(), ready=True)
        r = c.post("/analyze/batch", json={"items": [{"id": "a", "text": "A post with enough words to analyse here."},
                                                     {"id": "b", "text": "Another post with enough words in it.",
                                                      "url": "https://www.infowars.com/x"}]})
        assert r.status_code == 200
        out = {x["id"]: x for x in r.json()}
        assert out["b"]["verdict"] == "LIKELY_FALSE"
