"""Tests for fixed-FPR calibration math, metrics helpers, and Gemini JSON parsing."""

from __future__ import annotations

import numpy as np

from eval.benchmark_gemini import parse_llm_label
from src.pipeline.genai_explainer import build_brief_prompt, parse_analyst_brief_json
from src.training.evaluate import binary_metrics, latency_summary
from src.training.train_tabular import calibrate_threshold_at_max_fpr


def test_calibrate_threshold_respects_max_fpr():
    y_true = np.array([0] * 100 + [1] * 20)
    rng = np.random.default_rng(7)
    neg_scores = np.clip(rng.normal(0.20, 0.12, size=100), 0.0, 0.95)
    neg_scores[0] = 0.85  # 1 hard negative
    pos_scores = np.clip(rng.normal(0.88, 0.06, size=20), 0.5, 1.0)
    scores = np.concatenate([neg_scores, pos_scores])

    cal = calibrate_threshold_at_max_fpr(y_true, scores, max_fpr=0.01)
    assert cal["fpr"] <= 0.01
    assert cal["recall"] >= 0.80


def test_binary_metrics_and_latency_summary():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    m = binary_metrics(y_true, y_pred)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert m["recall"] == 1.0
    assert m["fpr"] == 0.5

    lat = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert lat["p50_ms"] == 3.0
    assert lat["p99_ms"] >= lat["p95_ms"]


def test_genai_brief_parsing_and_llm_label_parser():
    fenced = """```json
    {
        "risk_level": "HIGH",
        "summary": "Suspicious urgency and IP URL.",
        "recommended_action": "Block message.",
        "evidence_points": ["ip_url"]
    }
    ```"""
    brief = parse_analyst_brief_json(fenced)
    assert brief is not None
    assert brief.risk_level == "HIGH"
    assert parse_analyst_brief_json("not json") is None

    prompt = build_brief_prompt("SCAM", 0.95, "L1_RULES", ["ip_url"], [], [])
    assert "Use ONLY the structured signals" in prompt

    assert parse_llm_label("SCAM") == 1
    assert parse_llm_label("BENIGN") == 0
    assert parse_llm_label('{"is_scam": true}') == 1
    assert parse_llm_label('{"is_scam": false}') == 0
