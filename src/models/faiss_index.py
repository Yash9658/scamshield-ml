"""FAISS cosine similarity index for unseen/variant scam template matching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SimilarMatch:
    similarity: float
    preview: str
    source: str
    match_strength: str  # "none" | "soft" | "strong"


class FaissTemplateIndex:
    """Wraps IndexFlatIP over L2-normalized known-scam embeddings."""

    def __init__(self, index: object, metadata: list[dict[str, str]]) -> None:
        self.index = index
        self.metadata = metadata

    @classmethod
    def load(cls, index_path: Path, meta_path: Path) -> FaissTemplateIndex:
        import faiss

        idx = faiss.read_index(str(index_path))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(index=idx, metadata=meta)

    @property
    def ntotal(self) -> int:
        return int(getattr(self.index, "ntotal", 0))

    def search(
        self,
        embedding: np.ndarray,
        top_k: int = 3,
        strong_threshold: float = 0.84,
        soft_threshold: float = 0.72,
    ) -> list[SimilarMatch]:
        if self.ntotal == 0 or embedding.size == 0:
            return []
        vec = embedding.astype(np.float32).reshape(1, -1)
        scores, indices = self.index.search(vec, min(top_k, self.ntotal))
        matches: list[SimilarMatch] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(self.metadata):
                continue
            sim = float(score)
            if sim >= strong_threshold:
                strength = "strong"
            elif sim >= soft_threshold:
                strength = "soft"
            else:
                strength = "none"
            info = self.metadata[int(idx)]
            matches.append(
                SimilarMatch(
                    similarity=round(sim, 4),
                    preview=str(info.get("preview", ""))[:140],
                    source=str(info.get("source", "unknown")),
                    match_strength=strength,
                )
            )
        return matches


def build_and_save_faiss_index(
    embeddings: np.ndarray,
    metadata: list[dict[str, str]],
    index_path: Path,
    meta_path: Path,
) -> int:
    """Build an exact cosine IndexFlatIP over L2-normalized scam embeddings."""
    import faiss

    if embeddings.shape[0] == 0:
        raise ValueError("Cannot build FAISS index with zero embeddings.")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = (embeddings / np.clip(norms, 1e-9, None)).astype(np.float32)

    index = faiss.IndexFlatIP(normed.shape[1])
    index.add(normed)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return int(index.ntotal)
