"""ScamShield-ML FastAPI service with auth, rate limiting, and privacy-safe logs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from src.api.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    SessionClassifyResponse,
    SessionSummaryResponse,
)
from src.config import load_config
from src.pipeline.engine import ScamShieldEngine
from src.pipeline.genai_explainer import generate_analyst_brief
from src.pipeline.session import SessionTracker

logger = logging.getLogger("scamshield.api")
logging.basicConfig(level=logging.INFO, format="%(message)s")


class SlidingWindowRateLimiter:
    """Simple per-client in-memory sliding-window rate limiter (use Nginx/API GW in scale)."""

    def __init__(self, max_per_minute: int = 60) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, client_key: str) -> bool:
        if self.max_per_minute <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        bucket = self._hits[client_key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_per_minute:
            return False
        bucket.append(now)
        return True


def build_privacy_safe_log(
    event: str,
    text: str,
    route_taken: str,
    score: float,
    is_scam: bool,
    latency_ms: float,
    used_transformer: bool,
) -> dict[str, Any]:
    """Build structured audit log WITHOUT storing raw user message text or PII."""
    text_hash = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return {
        "event": event,
        "text_sha256_12": text_hash,
        "text_len": len(text),
        "route_taken": route_taken,
        "score": round(score, 4),
        "is_scam": is_scam,
        "used_transformer": used_transformer,
        "latency_ms": round(latency_ms, 3),
    }


def create_app(
    engine_override: Any | None = None,
    cfg_override: dict[str, Any] | None = None,
) -> FastAPI:
    """App factory supporting clean engine injection for unit/integration tests."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        cfg = cfg_override or load_config()
        application.state.cfg = cfg

        api_key = os.environ.get("SCAMSHIELD_API_KEY", "")
        require_key = bool(cfg.get("api", {}).get("require_api_key", False))
        if require_key and not api_key:
            raise RuntimeError("REQUIRE_API_KEY=true requires SCAMSHIELD_API_KEY to be set.")
        application.state.api_key = api_key
        application.state.require_api_key = require_key
        application.state.rate_limiter = SlidingWindowRateLimiter(
            max_per_minute=int(cfg.get("api", {}).get("rate_limit_per_minute", 60))
        )
        application.state.sessions = SessionTracker.from_env(cfg)

        if engine_override is not None:
            application.state.engine = engine_override
        elif os.environ.get("TESTING") == "1":
            application.state.engine = None
        else:
            application.state.engine = ScamShieldEngine.from_config(cfg)
        yield

    application = FastAPI(
        title="ScamShield-ML API",
        version="0.1.0",
        description=(
            "Cascade phishing & scam triage engine: "
            "L1 Rules -> L2 XGBoost -> L3 lazy INT8 ONNX Transformer -> "
            "FAISS similarity + SHAP + optional Gemini brief."
        ),
        lifespan=lifespan,
    )

    cfg_cors = (cfg_override or load_config()).get("api", {}).get("cors_origins", [])
    if cfg_cors:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=cfg_cors,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key"],
        )

    def verify_api_key(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> None:
        if not request.app.state.require_api_key:
            return
        expected = request.app.state.api_key
        if not x_api_key or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key.")

    def check_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        if not request.app.state.rate_limiter.allow(client_host):
            raise HTTPException(status_code=429, detail="Rate limit exceeded.")

    def get_engine(request: Request) -> Any:
        engine = request.app.state.engine
        if engine is None:
            raise HTTPException(
                status_code=503, detail="Inference engine not loaded (missing artifacts)."
            )
        return engine

    @application.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        cfg = request.app.state.cfg
        engine = request.app.state.engine
        return HealthResponse(
            status="ok",
            engine_loaded=engine is not None,
            artifact_source=str(cfg.get("artifacts", {}).get("source", "local")),
            session_backend=request.app.state.sessions.backend,
            faiss_vectors=int(getattr(engine, "faiss_vectors", 0)) if engine else 0,
            genai_enabled=bool(
                cfg.get("genai", {}).get("enabled") and os.environ.get("GEMINI_API_KEY")
            ),
        )

    @application.post(
        "/v1/classify",
        response_model=ClassifyResponse,
        dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
    )
    def classify(body: ClassifyRequest, request: Request) -> ClassifyResponse:
        max_len = int(request.app.state.cfg.get("api", {}).get("max_text_len", 4000))
        if len(body.text) > max_len:
            raise HTTPException(status_code=422, detail=f"text exceeds max_text_len={max_len}")

        engine = get_engine(request)
        res = engine.classify(body.text, include_shap=body.include_shap)
        brief = (
            generate_analyst_brief(
                cfg=request.app.state.cfg,
                verdict=res.verdict,
                score=res.final_score,
                route_taken=res.route_taken,
                signals=res.signals,
                shap_top5=res.shap_top5,
                similar_matches=res.similar_matches,
            )
            if body.include_brief
            else None
        )
        logger.info(
            json.dumps(
                build_privacy_safe_log(
                    event="classify",
                    text=body.text,
                    route_taken=res.route_taken,
                    score=res.final_score,
                    is_scam=res.is_scam,
                    latency_ms=res.latency_ms,
                    used_transformer=res.used_transformer,
                )
            )
        )
        return ClassifyResponse(
            verdict=res.verdict,
            is_scam=res.is_scam,
            final_score=res.final_score,
            route_taken=res.route_taken,
            used_transformer=res.used_transformer,
            xgb_score=res.xgb_score,
            transformer_score=res.transformer_score,
            faiss_bonus=res.faiss_bonus,
            primary_domain=res.primary_domain,
            signals=res.signals,
            shap_top5=res.shap_top5,
            similar_matches=res.similar_matches,
            analyst_brief=brief,
            latency_ms=res.latency_ms,
        )

    @application.post(
        "/v1/session/{session_id}/classify",
        response_model=SessionClassifyResponse,
        dependencies=[Depends(verify_api_key), Depends(check_rate_limit)],
    )
    def classify_session(
        body: ClassifyRequest,
        request: Request,
        session_id: str = Path(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
    ) -> SessionClassifyResponse:
        engine = get_engine(request)
        res = engine.classify(body.text, include_shap=body.include_shap)
        threshold = float(getattr(engine, "final_threshold", 0.50))
        sess = request.app.state.sessions.record_and_score(
            session_id=session_id,
            base_score=res.final_score,
            is_scam=res.is_scam,
            primary_domain=res.primary_domain,
            route_taken=res.route_taken,
            threshold=threshold,
        )
        brief = (
            generate_analyst_brief(
                cfg=request.app.state.cfg,
                verdict="SCAM" if sess["adjusted_is_scam"] else "BENIGN",
                score=sess["adjusted_score"],
                route_taken=res.route_taken,
                signals=res.signals + sess["escalation_reasons"],
                shap_top5=res.shap_top5,
                similar_matches=res.similar_matches,
            )
            if body.include_brief
            else None
        )
        return SessionClassifyResponse(
            verdict="SCAM" if sess["adjusted_is_scam"] else "BENIGN",
            is_scam=sess["adjusted_is_scam"],
            final_score=sess["adjusted_score"],
            route_taken=res.route_taken,
            used_transformer=res.used_transformer,
            xgb_score=res.xgb_score,
            transformer_score=res.transformer_score,
            faiss_bonus=res.faiss_bonus,
            primary_domain=res.primary_domain,
            signals=res.signals,
            shap_top5=res.shap_top5,
            similar_matches=res.similar_matches,
            analyst_brief=brief,
            latency_ms=res.latency_ms,
            session_id=sess["session_id"],
            event_count=sess["event_count"],
            prior_scam_hits=sess["prior_scam_hits"],
            session_boost=sess["session_boost"],
            escalation_reasons=sess["escalation_reasons"],
        )

    @application.get(
        "/v1/session/{session_id}/summary",
        response_model=SessionSummaryResponse,
        dependencies=[Depends(verify_api_key)],
    )
    def session_summary(
        request: Request,
        session_id: str = Path(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
    ) -> SessionSummaryResponse:
        return SessionSummaryResponse(**request.app.state.sessions.summary(session_id))

    @application.delete(
        "/v1/session/{session_id}",
        dependencies=[Depends(verify_api_key)],
    )
    def clear_session(
        request: Request,
        session_id: str = Path(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
    ) -> dict[str, str]:
        request.app.state.sessions.clear(session_id)
        return {"status": "cleared", "session_id": session_id}

    return application


app = create_app()
