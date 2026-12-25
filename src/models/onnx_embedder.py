"""Pure ONNX Runtime + HuggingFace tokenizers MiniLM embedder (zero PyTorch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class OnnxMiniLMEmbedder:
    """Computes L2-normalized mean-pooled embeddings using INT8/FP32 ONNX Runtime."""

    def __init__(self, onnx_path: Path, tokenizer_path: Path, max_len: int = 128) -> None:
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

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of texts into float32 L2-normalized embeddings."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        encoded = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encoded], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self.session.run(None, feeds)
        token_embs = outputs[0]  # (batch, seq_len, hidden_dim)
        if token_embs.ndim == 2:
            pooled = token_embs
        else:
            mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            denom = np.clip(mask.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = (token_embs * mask).sum(axis=1) / denom

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, a_min=1e-9, a_max=None)
        return normalized.astype(np.float32)
