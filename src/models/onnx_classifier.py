"""Pure ONNX Runtime + HuggingFace tokenizers binary sequence classifier (zero PyTorch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _softmax_prob_positive(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return probs[:, 1].astype(np.float32)


class OnnxSequenceClassifier:
    """Runs lazy L3 phishing classification with DistilBERT/DeBERTa INT8 ONNX."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, max_len: int = 256) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=max_len)
        self.tokenizer.enable_padding(length=None)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def predict_proba_batch(self, texts: list[str]) -> np.ndarray:
        """Return P(scam=1) for each input text."""
        if not texts:
            return np.empty((0,), dtype=np.float32)

        encoded = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = self.session.run(None, feeds)[0]
        if logits.ndim == 2 and logits.shape[1] == 2:
            return _softmax_prob_positive(logits)
        # Single-logit fallback
        return (1.0 / (1.0 + np.exp(-logits.reshape(-1)))).astype(np.float32)

    def predict_proba(self, text: str) -> float:
        return float(self.predict_proba_batch([text])[0])
