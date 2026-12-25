"""FastAPI endpoint tests covering 200 classify, auth, rate limit, sessions & safe logging."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import build_privacy_safe_log, create_app  # noqa: E402
from src.pipeline.engine import ClassificationResult  # noqa: E402


class MockEngine:
    final_threshold = 0.50
    faiss_vectors = 42

    def classify(self, text: str, include_shap: bool = True) -> ClassificationResult:
        scam = "otp" in text.lower()
        return ClassificationResult(
            verdict="SCAM" if scam else "BENIGN",
            is_scam=scam,
            final_score=0.96 if scam else 0.05,
            route_taken="L1_RULES" if scam else "L2_FAST_SAFE",
            used_transformer=False,
            xgb_score=None if scam else 0.05,
            transformer_score=None,
            faiss_bonus=0.0,
            primary_domain="evil.xyz" if scam else "",
            signals=["direct_secret_or_otp_harvesting_request"] if scam else [],
            shap_top5=[{"feature": "urgency_hits", "contribution": 0.42, "value": 1.0}]
            if include_shap
            else [],
            similar_matches=[],
            latency_ms=1.2,
        )


def test_health_and_classify_200():
    cfg = {
        "artifacts": {"source": "local"},
        "api": {"max_text_len": 4000, "rate_limit_per_minute": 60, "require_api_key": False},
        "genai": {"enabled": False},
        "session": {"max_events": 10, "ttl_seconds": 3600, "max_sessions": 50},
    }
    app = create_app(engine_override=MockEngine(), cfg_override=cfg)
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["engine_loaded"] is True
        assert h.json()["faiss_vectors"] == 42

        r = client.post("/v1/classify", json={"text": "Share your OTP now", "include_shap": True})
        assert r.status_code == 200
        data = r.json()
        assert data["verdict"] == "SCAM"
        assert data["route_taken"] == "L1_RULES"
        assert len(data["shap_top5"]) == 1

        s = client.post("/v1/session/user_1/classify", json={"text": "Share your OTP now"})
        assert s.status_code == 200
        assert s.json()["event_count"] == 1
        assert client.get("/v1/session/user_1/summary").json()["scam_hits"] == 1
        assert client.delete("/v1/session/user_1").status_code == 200


def test_api_key_auth_and_rate_limit(monkeypatch):
    monkeypatch.setenv("SCAMSHIELD_API_KEY", "secret-test-key")
    cfg = {
        "artifacts": {"source": "local"},
        "api": {"max_text_len": 4000, "rate_limit_per_minute": 1, "require_api_key": True},
        "genai": {"enabled": False},
        "session": {"max_events": 10, "ttl_seconds": 3600, "max_sessions": 50},
    }
    app = create_app(engine_override=MockEngine(), cfg_override=cfg)
    with TestClient(app) as client:
        assert client.post("/v1/classify", json={"text": "hi"}).status_code == 401
        ok = client.post(
            "/v1/classify",
            json={"text": "hi"},
            headers={"X-API-Key": "secret-test-key"},
        )
        assert ok.status_code == 200
        rl = client.post(
            "/v1/classify",
            json={"text": "hi again"},
            headers={"X-API-Key": "secret-test-key"},
        )
        assert rl.status_code == 429


def test_privacy_safe_log_omits_raw_message():
    secret = "My secret banking password is 123456"
    entry = build_privacy_safe_log("classify", secret, "L2_FAST_SAFE", 0.05, False, 1.1, False)
    assert secret not in str(entry)
    assert "text_sha256_12" in entry
    assert entry["text_len"] == len(secret)
