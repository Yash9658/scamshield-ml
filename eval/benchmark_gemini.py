"""Benchmark Gemini zero-shot classification vs. ScamShield-ML cascade.

Compares accuracy/F1/FPR, p50/p95 latency, and estimated API cost per 10k messages
on the exact same stratified held-out test sample.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from src.config import load_config
from src.pipeline.engine import ScamShieldEngine
from src.training.evaluate import binary_metrics, latency_summary


def parse_llm_label(raw_text: str) -> int:
    """Parse strict JSON or YES/SCAM token from Gemini zero-shot output."""
    text = (raw_text or "").strip().upper()
    if '"IS_SCAM": TRUE' in text or '"IS_SCAM":TRUE' in text:
        return 1
    if '"IS_SCAM": FALSE' in text or '"IS_SCAM":FALSE' in text:
        return 0
    return 1 if text.startswith("SCAM") or text.startswith("YES") else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Gemini zero-shot vs Cascade ML.")
    parser.add_argument("--data-csv", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-json", type=Path, default=Path("results/gemini_benchmark.json"))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--input-cost-per-1m", type=float, default=0.10)
    parser.add_argument("--output-cost-per-1m", type=float, default=0.40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY in environment before running benchmark_gemini.py.")

    import pandas as pd
    from google import genai

    cfg = load_config()
    cfg["artifacts"]["source"] = "local"
    cfg["artifacts"]["local_dir"] = str(args.artifacts_dir)
    model_name = os.environ.get("GEMINI_MODEL", cfg["genai"]["model"])

    df = pd.read_csv(args.data_csv)
    n_pos = min(args.sample_size // 2, int((df["label"] == 1).sum()))
    n_neg = min(args.sample_size - n_pos, int((df["label"] == 0).sum()))
    sample = pd.concat(
        [
            df[df["label"] == 1].sample(n=n_pos, random_state=args.seed),
            df[df["label"] == 0].sample(n=n_neg, random_state=args.seed),
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=args.seed)

    texts = sample["text"].astype(str).tolist()
    y_true = sample["label"].astype(int).to_numpy()

    # Cascade benchmark
    engine = ScamShieldEngine.from_config(cfg)
    casc_preds, casc_lat = [], []
    for t in texts:
        r = engine.classify(t, include_shap=False)
        casc_preds.append(int(r.is_scam))
        casc_lat.append(r.latency_ms)

    # Gemini zero-shot benchmark
    client = genai.Client(api_key=api_key)
    gem_preds, gem_lat = [], []
    total_in_tok = 0
    total_out_tok = 0

    for t in texts:
        prompt = (
            "Classify whether this SMS/email is phishing/scam (SCAM) or legitimate (BENIGN). "
            "Reply with ONLY one word: SCAM or BENIGN.\n\n"
            f"MESSAGE:\n{t[:1200]}"
        )
        t0 = time.perf_counter()
        resp = client.models.generate_content(model=model_name, contents=prompt)
        gem_lat.append((time.perf_counter() - t0) * 1000.0)
        gem_preds.append(parse_llm_label(getattr(resp, "text", "")))
        usage = getattr(resp, "usage_metadata", None)
        if usage is not None:
            total_in_tok += int(getattr(usage, "prompt_token_count", 0) or 0)
            total_out_tok += int(getattr(usage, "candidates_token_count", 0) or 0)

    n = max(1, len(texts))
    est_cost_10k = (
        ((total_in_tok / n) * 10_000 / 1_000_000) * args.input_cost_per_1m
        + ((total_out_tok / n) * 10_000 / 1_000_000) * args.output_cost_per_1m
    )

    out = {
        "sample_size": len(texts),
        "positive_count": int(y_true.sum()),
        "gemini_model": model_name,
        "cascade_ml": {
            **binary_metrics(y_true, np.asarray(casc_preds)),
            "latency": latency_summary(casc_lat),
            "est_api_cost_per_10k_usd": 0.0,
        },
        "gemini_zero_shot": {
            **binary_metrics(y_true, np.asarray(gem_preds)),
            "latency": latency_summary(gem_lat),
            "total_input_tokens": total_in_tok,
            "total_output_tokens": total_out_tok,
            "est_api_cost_per_10k_usd": round(est_cost_10k, 4),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
