"""Tests for lazy cascade routing, FAISS bonus, and multi-message session escalation."""

from __future__ import annotations

import numpy as np

from src.models.faiss_index import SimilarMatch
from src.pipeline.engine import ScamShieldEngine
from src.pipeline.session import SessionTracker


class FakeXgb:
    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, _x):
        return np.array([[1.0 - self.prob, self.prob]], dtype=np.float32)


class FakeEmbedder:
    def encode(self, texts):
        return np.ones((len(texts), 384), dtype=np.float32) / np.sqrt(384.0)


class FakeTransformer:
    def __init__(self, prob: float) -> None:
        self.prob = prob
        self.calls = 0

    def predict_proba(self, _text: str) -> float:
        self.calls += 1
        return self.prob


class FakeFaiss:
    def __init__(self, strength: str, sim: float) -> None:
        self.strength = strength
        self.sim = sim

    @property
    def ntotal(self) -> int:
        return 10

    def search(self, _emb, **_kw):
        return [
            SimilarMatch(
                similarity=self.sim,
                preview="Known phishing lure",
                source="train",
                match_strength=self.strength,
            )
        ]


BASE_CFG = {
    "cascade": {
        "l1_hard_block_score": 0.99,
        "l2_fast_safe_cutoff": 0.10,
        "l2_fast_scam_cutoff": 0.90,
        "w_xgb": 0.45,
        "w_transformer": 0.55,
        "w_faiss_bonus": 0.15,
        "final_threshold": 0.50,
        "xgb_only_threshold": 0.50,
    },
    "features": {"use_embeddings_in_xgb": True},
    "faiss": {"top_k": 3, "strong_sim_threshold": 0.84, "soft_sim_threshold": 0.72},
    "session": {
        "max_events": 10,
        "ttl_seconds": 3600,
        "max_sessions": 100,
        "escalation_min_hits": 2,
        "escalation_boost": 0.15,
        "repeat_domain_boost": 0.10,
    },
}


def test_l1_short_circuits_before_ml_and_transformer():
    tx = FakeTransformer(0.1)
    engine = ScamShieldEngine(cfg=BASE_CFG, xgb_model=FakeXgb(0.01), transformer=tx)
    res = engine.classify("URGENT: Share your OTP now at http://198.51.100.2/login")
    assert res.route_taken == "L1_RULES"
    assert res.is_scam is True
    assert res.used_transformer is False
    assert tx.calls == 0


def test_l2_fast_safe_and_fast_scam_skip_transformer():
    tx = FakeTransformer(0.9)
    safe_engine = ScamShieldEngine(cfg=BASE_CFG, xgb_model=FakeXgb(0.04), transformer=tx)
    r_safe = safe_engine.classify("Hey, lunch at 1pm?")
    assert r_safe.route_taken == "L2_FAST_SAFE"
    assert r_safe.is_scam is False
    assert r_safe.used_transformer is False
    assert tx.calls == 0

    scam_engine = ScamShieldEngine(cfg=BASE_CFG, xgb_model=FakeXgb(0.95), transformer=tx)
    r_scam = scam_engine.classify("Claim your prize today at example.com")
    assert r_scam.route_taken == "L2_FAST_SCAM"
    assert r_scam.is_scam is True
    assert r_scam.used_transformer is False
    assert tx.calls == 0


def test_l2_uncertain_invokes_transformer_and_faiss_bonus():
    tx = FakeTransformer(0.70)
    engine = ScamShieldEngine(
        cfg=BASE_CFG,
        xgb_model=FakeXgb(0.30),
        embedder=FakeEmbedder(),
        transformer=tx,
        faiss_index=FakeFaiss("strong", 0.91),
    )
    res = engine.classify("Please confirm your updated delivery address soon")
    assert res.route_taken == "L3_CASCADE"
    assert res.used_transformer is True
    assert tx.calls == 1
    assert res.faiss_bonus == 0.15
    # 0.45*0.30 + 0.55*0.70 + 0.15 = 0.135 + 0.385 + 0.15 = 0.67
    assert res.final_score == 0.67
    assert res.is_scam is True


def test_session_tracker_escalates_on_repeated_hits_and_domain():
    tracker = SessionTracker(cfg=BASE_CFG)
    r1 = tracker.record_and_score("s1", 0.80, True, "bad.xyz", "L2_FAST_SCAM", 0.50)
    r2 = tracker.record_and_score("s1", 0.70, True, "other.xyz", "L2_FAST_SCAM", 0.50)
    r3 = tracker.record_and_score("s1", 0.30, False, "bad.xyz", "L3_CASCADE", 0.50)

    assert r1["session_boost"] == 0.0
    assert r2["session_boost"] == 0.0
    assert r3["session_boost"] == 0.25  # 0.15 multi-message + 0.10 repeat domain
    assert r3["adjusted_score"] == 0.55
    assert r3["adjusted_is_scam"] is True
    assert "multi_message_escalation" in r3["escalation_reasons"]
    assert "repeated_flagged_domain" in r3["escalation_reasons"]

    summ = tracker.summary("s1")
    assert summ["event_count"] == 3
    assert summ["scam_hits"] == 3
    tracker.clear("s1")
    assert tracker.summary("s1")["event_count"] == 0
