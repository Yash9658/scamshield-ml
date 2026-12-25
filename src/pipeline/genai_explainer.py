"""Optional Gemini-powered Pydantic-grounded analyst summary from SHAP + FAISS."""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AnalystBrief(BaseModel):
    risk_level: str = Field(description="LOW | MEDIUM | HIGH")
    summary: str = Field(description="Concise 1-2 sentence explanation grounded in model signals.")
    recommended_action: str = Field(description="Concrete user action, e.g. block, warn, or allow.")
    evidence_points: list[str] = Field(default_factory=list)


def parse_analyst_brief_json(raw_text: str) -> AnalystBrief | None:
    """Safely parse and validate Gemini JSON output (stripping markdown fences)."""
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        payload = json.loads(cleaned)
        return AnalystBrief.model_validate(payload)
    except Exception:
        return None


def build_brief_prompt(
    verdict: str,
    score: float,
    route_taken: str,
    signals: list[str],
    shap_top5: list[dict[str, float | str]],
    similar_matches: list[dict[str, str | float]],
) -> str:
    """Build a grounding-strict prompt without sending full raw user PII."""
    evidence = {
        "verdict": verdict,
        "risk_score": score,
        "cascade_route": route_taken,
        "rule_signals": signals[:6],
        "shap_top5": shap_top5[:5],
        "similar_flagged_count": sum(
            1 for m in similar_matches if m.get("match_strength") in ("soft", "strong")
        ),
    }
    return (
        "You are a security triage assistant. Write a concise JSON object with keys "
        "`risk_level` (LOW|MEDIUM|HIGH), `summary` (1-2 plain sentences), "
        "`recommended_action` (1 short action), and `evidence_points` (up to 3 strings). "
        "Use ONLY the structured signals below — do not invent URLs, brands, or facts.\n"
        f"SIGNALS:\n{json.dumps(evidence, indent=2)}"
    )


def generate_analyst_brief(
    cfg: dict[str, Any],
    verdict: str,
    score: float,
    route_taken: str,
    signals: list[str],
    shap_top5: list[dict[str, float | str]],
    similar_matches: list[dict[str, str | float]],
) -> AnalystBrief | None:
    """Call Gemini only when GENAI_ENABLED=true and GEMINI_API_KEY is configured."""
    genai_cfg = cfg.get("genai", {})
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not genai_cfg.get("enabled") or not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        prompt = build_brief_prompt(
            verdict=verdict,
            score=score,
            route_taken=route_taken,
            signals=signals,
            shap_top5=shap_top5,
            similar_matches=similar_matches,
        )
        resp = client.models.generate_content(
            model=str(genai_cfg.get("model", "gemini-2.5-flash")),
            contents=prompt,
        )
        return parse_analyst_brief_json(getattr(resp, "text", "") or "")
    except Exception as exc:
        logger.warning("GenAI brief skipped due to error: %s", exc)
        return None
