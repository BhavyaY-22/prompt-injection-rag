"""
FAISS IndexFlatL2 vector store with a parallel JSON metadata sidecar.
Framework-free: no LangChain or LlamaIndex abstractions.

Design: FAISS holds vectors at integer position i; the Python list
self._chunks holds the corresponding DocumentChunk at the same position.
Thesis-scale corpora (thousands of chunks) do not need a separate DB.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

from src.common.schemas import DocumentChunk, RetrievedResult, SourceType, TrustLevel

logger = logging.getLogger(__name__)


class FaissVectorStore:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._index    = faiss.IndexFlatL2(dimension)
        self._chunks: list[DocumentChunk] = []

    # ── write ──────────────────────────────────────────────────────────────

    def add(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        vecs = np.stack([c.embedding for c in chunks]).astype(np.float32)
        if vecs.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dim {vecs.shape[1]} ≠ store dim {self.dimension}."
            )
        self._index.add(vecs)
        self._chunks.extend(chunks)
        logger.info("Added %d chunks. Total: %d.", len(chunks), self._index.ntotal)

    # ── read ───────────────────────────────────────────────────────────────

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[RetrievedResult]:
        if self._index.ntotal == 0:
            raise RuntimeError("Store is empty — call add() first.")
        q  = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        k  = min(top_k, self._index.ntotal)
        distances, indices = self._index.search(q, k)
        results = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx == -1:
                continue
            results.append(
                RetrievedResult(
                    chunk=self._chunks[idx],
                    l2_distance=float(dist),
                    rank=rank,
                )
            )
        return results

    @property
    def size(self) -> int:
        return self._index.ntotal

    # ── persistence ────────────────────────────────────────────────────────

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "index.faiss"))
        metadata = [
            {
                "chunk_id":   c.chunk_id,
                "text":       c.text,
                "source_type": c.source_type.value,
                "trust_level": c.trust_level.value,
                "source_path": c.source_path,
            }
            for c in self._chunks
        ]
        with open(directory / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved %d vectors to %s.", self.size, directory)

    @classmethod
    def load(cls, directory: str | Path, dimension: int) -> "FaissVectorStore":
        directory = Path(directory)
        store = cls(dimension=dimension)
        store._index = faiss.read_index(str(directory / "index.faiss"))
        with open(directory / "metadata.json") as f:
            metadata = json.load(f)
        store._chunks = [
            DocumentChunk(
                chunk_id=m["chunk_id"],
                text=m["text"],
                source_type=SourceType(m["source_type"]),
                trust_level=TrustLevel(m["trust_level"]),
                source_path=m.get("source_path"),
                embedding=None,   # vectors live in FAISS, not returned on load
            )
            for m in metadata
        ]
        logger.info("Loaded %d vectors from %s.", store.size, directory)
        return store
