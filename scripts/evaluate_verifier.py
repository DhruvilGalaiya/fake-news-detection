"""Evaluate the live-evidence layer on fresh data.

Claims:
  * FALSE claims  - recent fact-checked claims (2025-26 ClaimReview holdout, rated false/misleading)
  * TRUE claims   - headlines of articles published in the last days by trusted outlets (RSS holdout);
                    the outlet's own domain is excluded from the evidence (no self-corroboration)

Modes (evidence gathered once per claim, then fused three ways):
  * factcheck_lookup - offline ClaimReview index only (claim may already be fact-checked: realistic, optimistic)
  * web_only         - live web search with ALL fact-checker evidence removed (pure corroboration / refutation)
  * deployed         - both together, as the extension uses it

    python scripts/evaluate_verifier.py --n 40
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import asdict

import pandas as pd

from verilens.brain import Brain
from verilens.config import PROCESSED_DIR, SEED
from verilens.models.evaluate import update_metrics
from verilens.verify.credibility import lookup
from verilens.verify.fusion import fuse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("verifier")
NEG = {"FALSE", "LIKELY_FALSE", "MISLEADING"}
POS = {"VERIFIED", "LIKELY_TRUE"}


def pick_claims(n: int) -> pd.DataFrame:
    hold = pd.read_parquet(PROCESSED_DIR / "holdout.parquet")
    fake = hold[(hold.source_dataset == "claimreview_fresh") & (hold.label == 0) & hold.n_words.between(6, 45)]
    fake = fake.sample(min(n, len(fake)), random_state=SEED).assign(claim=lambda d: d.full_text, page_url="")
    real = hold[(hold.source_dataset == "rss_fresh") & (hold.label == 1) & (hold.title.str.split().str.len() >= 6)]
    real = real.sort_values("date", ascending=False).head(n * 3).sample(min(n, len(real)), random_state=SEED)
    real = real.assign(claim=lambda d: d.title, page_url=lambda d: d.url)
    return pd.concat([fake, real], ignore_index=True)[["id", "claim", "label", "page_url", "date", "domain"]]


async def run(n: int):
    brain = Brain()
    claims = pick_claims(n)
    log.info("evaluating %d claims (%d false / %d true)", len(claims), (claims.label == 0).sum(), (claims.label == 1).sum())
    rows = []
    for _i, r in claims.iterrows():
        t = time.time()
        content = brain.content.predict([r.claim])[0]
        fc_ev = await brain.gather_evidence([r.claim], r.page_url, web=False)
        web_ev = await brain.gather_evidence([r.claim], r.page_url, exclude_factchecks_after="0000", web=True)
        page = asdict(lookup(r.page_url)) if r.page_url else None
        sig = {"clickbait": 0, "manipulation": 0}
        out = {"id": r.id, "label": int(r.label), "claim": r.claim, "p_fake": content["p_fake"]}
        # page source prior is not used here: we judge the claim text, not the outlet that published it
        for mode, ev in (("content_only", None), ("factcheck_lookup", fc_ev), ("web_only", web_ev), ("deployed", fc_ev + web_ev)):
            v = fuse({"p_fake": content["p_fake"]}, sig, ev, None, text_type="claim")
            out[f"{mode}_verdict"] = v.verdict
            out[f"{mode}_by"] = v.decided_by
        out["n_web_evidence"] = len(web_ev)
        out["web_sources"] = ", ".join(sorted({e["source_name"] for e in web_ev if e["stance"] != "unrelated"})[:5])
        _ = page
        rows.append(out)
        log.info("[%d/%d] label=%d deployed=%-12s web=%-12s (%.1fs) %s", len(rows), len(claims), r.label,
                 out["deployed_verdict"], out["web_only_verdict"], time.time() - t, r.claim[:70])
        await asyncio.sleep(1.0)  # be polite to free search endpoints
    df = pd.DataFrame(rows)
    df.to_parquet(PROCESSED_DIR / "verifier_eval.parquet", index=False)

    summary = {}
    for mode in ("content_only", "factcheck_lookup", "web_only", "deployed"):
        v = df[f"{mode}_verdict"]
        fake, real = df.label == 0, df.label == 1
        decided = v != "UNVERIFIED"
        correct = (fake & v.isin(NEG)) | (real & v.isin(POS))
        summary[mode] = {
            "false_claims_caught": float(v[fake].isin(NEG).mean()),
            "true_claims_confirmed": float(v[real].isin(POS).mean()),
            "true_claims_wrongly_flagged": float(v[real].isin(NEG).mean()),
            "false_claims_wrongly_confirmed": float(v[fake].isin(POS).mean()),
            "coverage_decided": float(decided.mean()),
            "accuracy_when_decided": float(correct[decided].mean()) if decided.any() else None,
            "accuracy_overall_unverified_counts_wrong": float(correct.mean()),
        }
        log.info("%-16s %s", mode, {k: round(x, 3) for k, x in summary[mode].items() if x is not None})
    examples = df.sample(min(12, len(df)), random_state=1)[["claim", "label", "deployed_verdict", "web_only_verdict", "web_sources"]]
    update_metrics("verifier", {"n_claims": int(len(df)), "summary": summary,
                                "examples": json.loads(examples.to_json(orient="records"))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    asyncio.run(run(ap.parse_args().n))
