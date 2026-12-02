from __future__ import annotations

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=100_000, description="Article body, post or claim")
    title: str = Field("", max_length=1000)
    url: str = Field("", max_length=4000)
    explain: bool = True


class BatchItem(BaseModel):
    id: str = Field(..., max_length=200)
    text: str = Field(..., min_length=10, max_length=20_000)
    url: str = Field("", max_length=4000)


class BatchRequest(BaseModel):
    items: list[BatchItem] = Field(..., min_length=1, max_length=40)


class BatchResult(BaseModel):
    id: str
    verdict: str
    headline: str
    credibility_score: int
    p_fake: float
    flags: list[dict]
