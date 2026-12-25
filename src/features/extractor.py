"""Ordered feature vector builder with strict schema assertions for SHAP & XGBoost."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .signals import SignalReport, evaluate_signals, normalize_text, shannon_entropy, tokenize_words

EMBEDDING_DIM = 384

TABULAR_FEATURE_NAMES: list[str] = [
    "char_len",
    "word_count",
    "avg_word_len",
    "upper_ratio",
    "digit_ratio",
    "symbol_ratio",
    "exclamation_count",
    "shannon_entropy",
    "non_ascii_ratio",
    "url_count",
    "has_ip_url",
    "has_shortener_url",
    "has_risky_tld",
    "has_punycode_url",
    "has_at_in_url",
    "max_url_len",
    "max_subdomain_depth",
    "currency_count",
    "urgency_hits",
    "credential_hits",
    "brand_impersonation_hits",
    "phone_or_otp_hits",
]

N_TABULAR_FEATURES = len(TABULAR_FEATURE_NAMES)
assert N_TABULAR_FEATURES == 22, f"Expected 22 tabular features, got {N_TABULAR_FEATURES}"


def build_feature_names(include_embeddings: bool = True, emb_dim: int = EMBEDDING_DIM) -> list[str]:
    """Return the authoritative feature names aligned with extract_vector()."""
    if include_embeddings:
        return [f"emb_{i}" for i in range(emb_dim)] + TABULAR_FEATURE_NAMES
    return list(TABULAR_FEATURE_NAMES)


def extract_tabular_features(
    text: str, report: SignalReport | None = None
) -> tuple[np.ndarray, SignalReport]:
    """Extract the 22 deterministic lexical, URL, and lure features."""
    clean = normalize_text(text)
    sig = report or evaluate_signals(clean)
    url = sig.url_stats

    n_chars = len(clean)
    words = tokenize_words(clean)
    n_words = len(words)
    avg_word_len = (sum(len(w) for w in words) / n_words) if n_words else 0.0
    upper_ratio = (sum(1 for c in clean if c.isupper()) / n_chars) if n_chars else 0.0
    digit_ratio = (sum(1 for c in clean if c.isdigit()) / n_chars) if n_chars else 0.0
    symbol_ratio = (
        sum(1 for c in clean if not c.isalnum() and not c.isspace()) / n_chars
    ) if n_chars else 0.0
    non_ascii_ratio = (sum(1 for c in clean if ord(c) > 127) / n_chars) if n_chars else 0.0

    vec = np.array(
        [
            float(n_chars),
            float(n_words),
            float(avg_word_len),
            float(upper_ratio),
            float(digit_ratio),
            float(symbol_ratio),
            float(clean.count("!")),
            float(shannon_entropy(clean)),
            float(non_ascii_ratio),
            float(url.url_count),
            float(int(url.has_ip_url)),
            float(int(url.has_shortener_url)),
            float(int(url.has_risky_tld)),
            float(int(url.has_punycode_url)),
            float(int(url.has_at_in_url)),
            float(url.max_url_len),
            float(url.max_subdomain_depth),
            float(sig.currency_count),
            float(sig.urgency_hits),
            float(sig.credential_hits),
            float(sig.brand_impersonation_hits),
            float(sig.phone_or_otp_hits),
        ],
        dtype=np.float32,
    )
    assert vec.shape == (N_TABULAR_FEATURES,)
    return vec, sig


def extract_tabular_batch(texts: Iterable[str]) -> np.ndarray:
    """Vectorized-interface batch extraction of the 22 tabular features."""
    rows = [extract_tabular_features(t)[0] for t in texts]
    if not rows:
        return np.empty((0, N_TABULAR_FEATURES), dtype=np.float32)
    return np.vstack(rows)


def combine_features(
    tabular: np.ndarray, embeddings: np.ndarray | None = None
) -> np.ndarray:
    """Concatenate [embeddings, tabular] in canonical order for XGBoost & SHAP."""
    if embeddings is None:
        return tabular.astype(np.float32, copy=False)
    if tabular.ndim == 1:
        return np.concatenate([embeddings.astype(np.float32), tabular.astype(np.float32)], axis=0)
    return np.hstack([embeddings.astype(np.float32), tabular.astype(np.float32)])
