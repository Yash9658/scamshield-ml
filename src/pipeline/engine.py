"""ScamShieldEngine: 4-stage lazy cascade phishing & scam triage engine.

Pipeline:
  L1: Deterministic high-precision URL/OTP rules (~0 ms, immediate block).
  L2: XGBoost over [MiniLM-INT8 embeddings (384) + tabular/URL signals (22)].
      Skips L3 when score < l2_fast_safe_cutoff or score > l2_fast_scam_cutoff.
  L3: Lazy INT8 ONNX Transformer (DistilBERT/DeBERTa) invoked ONLY in uncertain band.
  L4: Calibrated ensemble + FAISS zero-day template similarity bonus + SHAP top-5.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.features.extractor import (
    EMBEDDING_DIM,
    build_feature_names,
    combine_features,
    extract_tabular_features,
)
from src.features.signals import evaluate_signals, normalize_text
from src.models.artifacts import resolve_artifacts_dir
from src.models.explainer import ShapFeatureExplainer
from src.models.faiss_index import FaissTemplateIndex
from src.models.onnx_classifier import OnnxSequenceClassifier
from src.models.onnx_embedder import OnnxMiniLMEmbedder


@dataclass
class ClassificationResult:
    verdict: str  # "SCAM" | "BENIGN"
    is_scam: bool
    final_score: float
    route_taken: str  # "L1_RULES" | "L2_FAST_SAFE" | "L2_FAST_SCAM" | "L3_CASCADE"
    used_transformer: bool
    xgb_score: float | None
    transformer_score: float | None
    faiss_bonus: float
    primary_domain: str
    signals: list[str] = field(default_factory=list)
    shap_top5: list[dict[str, float | str]] = field(default_factory=list)
    similar_matches: list[dict[str, str | float]] = field(default_factory=list)
    latency_ms: float = 0.0


class ScamShieldEngine:
    """Owns loaded serving models and executes lazy cascade classification."""

    def __init__(
        self,
        cfg: dict[str, Any],
        xgb_model: Any,
        scaler: Any | None = None,
        embedder: Any | None = None,
        transformer: Any | None = None,
        faiss_index: FaissTemplateIndex | None = None,
        explainer: ShapFeatureExplainer | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> None:
        self.cfg = cfg
        self.xgb_model = xgb_model
        self.scaler = scaler
        self.embedder = embedder
        self.transformer = transformer
        self.faiss_index = faiss_index
        self.explainer = explainer

        cascade = cfg.get("cascade", {})
        loaded = thresholds or {}
        self.l1_block_score = float(cascade.get("l1_hard_block_score", 0.99))
        self.fast_safe_cutoff = float(cascade.get("l2_fast_safe_cutoff", 0.10))
        self.fast_scam_cutoff = float(cascade.get("l2_fast_scam_cutoff", 0.90))
        self.w_xgb = float(loaded.get("w_xgb", cascade.get("w_xgb", 0.45)))
        self.w_transformer = float(
            loaded.get("w_transformer", cascade.get("w_transformer", 0.55))
        )
        self.w_faiss_bonus = float(cascade.get("w_faiss_bonus", 0.15))
        self.final_threshold = float(
            loaded.get("final_threshold", cascade.get("final_threshold", 0.50))
        )
        self.xgb_threshold = float(
            loaded.get("xgb_only_threshold", cascade.get("xgb_only_threshold", 0.50))
        )
        self.use_embeddings = bool(cfg.get("features", {}).get("use_embeddings_in_xgb", True))

        faiss_cfg = cfg.get("faiss", {})
        self.faiss_top_k = int(faiss_cfg.get("top_k", 3))
        self.faiss_strong = float(faiss_cfg.get("strong_sim_threshold", 0.84))
        self.faiss_soft = float(faiss_cfg.get("soft_sim_threshold", 0.72))

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ScamShieldEngine:
        """Load serving artifacts from local disk, AWS S3, or pinned HF Hub."""
        import joblib
        import xgboost as xgb

        art_dir: Path = resolve_artifacts_dir(cfg)
        files = cfg["artifacts"]["files"]
        models_cfg = cfg["models"]

        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(str(art_dir / files["xgb_model"]))

        scaler_path = art_dir / files["scaler"]
        scaler = joblib.load(scaler_path) if scaler_path.exists() else None

        thresholds_path = art_dir / files["thresholds"]
        thresholds = (
            json.loads(thresholds_path.read_text(encoding="utf-8"))
            if thresholds_path.exists()
            else {}
        )

        use_emb = bool(cfg.get("features", {}).get("use_embeddings_in_xgb", True))
        emb_onnx = art_dir / files["embedder_onnx"]
        emb_tok = art_dir / files["embedder_tokenizer"]
        embedder = (
            OnnxMiniLMEmbedder(emb_onnx, emb_tok, max_len=int(models_cfg["embedding_max_len"]))
            if use_emb and emb_onnx.exists() and emb_tok.exists()
            else None
        )

        tx_onnx = art_dir / files["transformer_onnx"]
        tx_tok = art_dir / files["transformer_tokenizer"]
        transformer = (
            OnnxSequenceClassifier(tx_onnx, tx_tok, max_len=int(models_cfg["transformer_max_len"]))
            if tx_onnx.exists() and tx_tok.exists()
            else None
        )

        idx_path = art_dir / files["faiss_index"]
        meta_path = art_dir / files["faiss_meta"]
        faiss_index = (
            FaissTemplateIndex.load(idx_path, meta_path)
            if idx_path.exists() and meta_path.exists()
            else None
        )

        feature_names = build_feature_names(
            include_embeddings=embedder is not None,
            emb_dim=int(models_cfg.get("embedding_dim", EMBEDDING_DIM)),
        )
        explainer = ShapFeatureExplainer(xgb_model, feature_names)

        return cls(
            cfg=cfg,
            xgb_model=xgb_model,
            scaler=scaler,
            embedder=embedder,
            transformer=transformer,
            faiss_index=faiss_index,
            explainer=explainer,
            thresholds=thresholds,
        )

    @property
    def faiss_vectors(self) -> int:
        return self.faiss_index.ntotal if self.faiss_index else 0

    def classify(self, text: str, include_shap: bool = True) -> ClassificationResult:
        """Classify a single SMS/email message via the lazy cascade pipeline."""
        start = time.perf_counter()
        clean = normalize_text(text)
        sig = evaluate_signals(clean)
        domain = sig.url_stats.primary_domain

        # L1: high-precision deterministic block
        if sig.hard_block:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ClassificationResult(
                verdict="SCAM",
                is_scam=True,
                final_score=self.l1_block_score,
                route_taken="L1_RULES",
                used_transformer=False,
                xgb_score=None,
                transformer_score=None,
                faiss_bonus=0.0,
                primary_domain=domain,
                signals=list(sig.hard_block_reasons),
                latency_ms=round(elapsed, 3),
            )

        # L2: feature extraction + optional MiniLM ONNX embedding + XGBoost
        tab_vec, _ = extract_tabular_features(clean, report=sig)
        emb_vec: np.ndarray | None = None
        if self.use_embeddings and self.embedder is not None:
            emb_vec = self.embedder.encode([clean])[0]

        feat_vec = combine_features(tab_vec, emb_vec)
        xgb_in = feat_vec.reshape(1, -1)
        if self.scaler is not None:
            xgb_in = self.scaler.transform(xgb_in)
        xgb_score = float(self.xgb_model.predict_proba(xgb_in)[0, 1])

        # FAISS zero-day template similarity lookup (when embeddings available)
        faiss_bonus = 0.0
        similar_matches: list[dict[str, str | float]] = []
        if emb_vec is not None and self.faiss_index is not None:
            matches = self.faiss_index.search(
                emb_vec,
                top_k=self.faiss_top_k,
                strong_threshold=self.faiss_strong,
                soft_threshold=self.faiss_soft,
            )
            if matches:
                top_match = matches[0]
                if top_match.match_strength == "strong":
                    faiss_bonus = self.w_faiss_bonus
                elif top_match.match_strength == "soft":
                    faiss_bonus = self.w_faiss_bonus * 0.5
            similar_matches = [
                {
                    "similarity": m.similarity,
                    "preview": m.preview,
                    "source": m.source,
                    "match_strength": m.match_strength,
                }
                for m in matches
            ]

        shap_top5 = (
            self.explainer.explain(feat_vec, top_k=5)
            if include_shap and self.explainer is not None
            else []
        )

        # Fast-exit check: skip L3 transformer if L2 is already decisive
        active_signals: list[str] = []
        if sig.url_stats.has_shortener_url:
            active_signals.append("url_shortener")
        if sig.url_stats.has_risky_tld:
            active_signals.append("risky_tld")
        if sig.urgency_hits:
            active_signals.append(f"urgency_hits={sig.urgency_hits}")
        if sig.credential_hits:
            active_signals.append(f"credential_hits={sig.credential_hits}")

        if xgb_score <= self.fast_safe_cutoff and faiss_bonus == 0.0:
            elapsed = (time.perf_counter() - start) * 1000.0
            return ClassificationResult(
                verdict="BENIGN",
                is_scam=False,
                final_score=round(xgb_score, 4),
                route_taken="L2_FAST_SAFE",
                used_transformer=False,
                xgb_score=round(xgb_score, 4),
                transformer_score=None,
                faiss_bonus=0.0,
                primary_domain=domain,
                signals=active_signals,
                shap_top5=shap_top5,
                similar_matches=similar_matches,
                latency_ms=round(elapsed, 3),
            )

        if xgb_score >= self.fast_scam_cutoff:
            boosted = min(1.0, xgb_score + faiss_bonus)
            elapsed = (time.perf_counter() - start) * 1000.0
            return ClassificationResult(
                verdict="SCAM",
                is_scam=True,
                final_score=round(boosted, 4),
                route_taken="L2_FAST_SCAM",
                used_transformer=False,
                xgb_score=round(xgb_score, 4),
                transformer_score=None,
                faiss_bonus=round(faiss_bonus, 4),
                primary_domain=domain,
                signals=active_signals,
                shap_top5=shap_top5,
                similar_matches=similar_matches,
                latency_ms=round(elapsed, 3),
            )

        # L3/L4: uncertain band -> invoke lazy ONNX Transformer + ensemble
        tx_score: float | None = None
        used_tx = False
        if self.transformer is not None:
            tx_score = float(self.transformer.predict_proba(clean))
            used_tx = True
            base = (self.w_xgb * xgb_score) + (self.w_transformer * tx_score)
            threshold = self.final_threshold
            route = "L3_CASCADE"
        else:
            base = xgb_score
            threshold = self.xgb_threshold
            route = "L2_FAST_SCAM" if xgb_score >= threshold else "L2_FAST_SAFE"

        final_score = min(1.0, base + faiss_bonus)
        is_scam = final_score >= threshold
        elapsed = (time.perf_counter() - start) * 1000.0

        return ClassificationResult(
            verdict="SCAM" if is_scam else "BENIGN",
            is_scam=is_scam,
            final_score=round(final_score, 4),
            route_taken=route,
            used_transformer=used_tx,
            xgb_score=round(xgb_score, 4),
            transformer_score=round(tx_score, 4) if tx_score is not None else None,
            faiss_bonus=round(faiss_bonus, 4),
            primary_domain=domain,
            signals=active_signals,
            shap_top5=shap_top5,
            similar_matches=similar_matches,
            latency_ms=round(elapsed, 3),
        )
