"""Strict Pydantic v2 request/response schemas for ScamShield-ML API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.pipeline.genai_explainer import AnalystBrief


class ClassifyRequest(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=4000, description="SMS or email text to triage."
    )
    include_shap: bool = Field(default=True, description="Return top-5 SHAP feature contributions.")
    include_brief: bool = Field(
        default=False, description="Optionally attach a Gemini-grounded analyst brief."
    )


class ShapDriver(BaseModel):
    feature: str
    contribution: float
    value: float


class SimilarTemplate(BaseModel):
    similarity: float
    preview: str
    source: str
    match_strength: str


class ClassifyResponse(BaseModel):
    verdict: str
    is_scam: bool
    final_score: float
    route_taken: str
    used_transformer: bool
    xgb_score: float | None = None
    transformer_score: float | None = None
    faiss_bonus: float = 0.0
    primary_domain: str = ""
    signals: list[str] = Field(default_factory=list)
    shap_top5: list[ShapDriver] = Field(default_factory=list)
    similar_matches: list[SimilarTemplate] = Field(default_factory=list)
    analyst_brief: AnalystBrief | None = None
    latency_ms: float


class SessionClassifyResponse(ClassifyResponse):
    session_id: str
    event_count: int
    prior_scam_hits: int
    session_boost: float
    escalation_reasons: list[str] = Field(default_factory=list)


class SessionSummaryResponse(BaseModel):
    session_id: str
    backend: str
    event_count: int
    scam_hits: int
    peak_score: float
    observed_domains: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    engine_loaded: bool
    artifact_source: str
    session_backend: str
    faiss_vectors: int
    genai_enabled: bool
