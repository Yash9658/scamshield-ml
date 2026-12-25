"""SHAP TreeExplainer wrapper returning human-readable top-K feature drivers."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ShapFeatureExplainer:
    """Explains XGBoost predictions using SHAP values with graceful fallback."""

    def __init__(self, model: Any, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        self._explainer: Any | None = None
        try:
            import shap

            self._explainer = shap.TreeExplainer(model)
        except Exception as exc:  # pragma: no cover - optional runtime dep
            logger.warning("SHAP TreeExplainer unavailable: %s", exc)

    def explain(self, features: np.ndarray, top_k: int = 5) -> list[dict[str, float | str]]:
        """Return top-K features ranked by absolute SHAP contribution."""
        if self._explainer is None:
            return []
        vec = features.reshape(1, -1)
        raw_vals = self._explainer.shap_values(vec)
        if isinstance(raw_vals, list):
            vals = np.asarray(raw_vals[-1]).reshape(-1)
        else:
            vals = np.asarray(raw_vals).reshape(-1)
        if vals.shape[0] != len(self.feature_names):
            return []

        top_idx = np.argsort(np.abs(vals))[::-1][:top_k]
        return [
            {
                "feature": self.feature_names[int(i)],
                "contribution": round(float(vals[int(i)]), 4),
                "value": round(float(vec[0, int(i)]), 4),
            }
            for i in top_idx
        ]
