from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)


class VectorService:
    def __init__(self, index_path: Path, metadata_path: Path, embedding_dim: int) -> None:
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim
        self.index: faiss.Index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata: list[dict[str, Any]] = []

    def load(self) -> None:
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            logger.info("Loaded FAISS index from %s", self.index_path)

        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            logger.info("Loaded metadata from %s", self.metadata_path)

    def add(self, embeddings: list[list[float]], metadata_rows: list[dict[str, Any]]) -> None:
        if not embeddings:
            return

        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.embedding_dim:
            raise ValueError("Embedding dimension does not match configured index dimension")

        self.index.add(vectors)
        self.metadata.extend(metadata_rows)

    def search(self, query_embedding: list[float], top_k: int) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []

        query = np.asarray([query_embedding], dtype="float32")
        if query.ndim != 2 or query.shape[1] != self.embedding_dim:
            raise ValueError("Query embedding dimension does not match configured index dimension")

        limit = min(top_k, self.count())
        _, indices = self.index.search(query, limit)

        results: list[dict[str, Any]] = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(self.metadata):
                continue
            results.append(self.metadata[idx])
        return results

    def save(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(self.metadata, ensure_ascii=True, indent=2),
            encoding="utf-8",
        )
        logger.info("Saved FAISS index and metadata")

    def count(self) -> int:
        return int(self.index.ntotal)
