"""
Ingestion pipeline — load → chunk → stamp provenance → embed → index → save.

Trust is stamped HERE at ingestion time, based on which subfolder a file
lives in under raw_documents/. It is never re-inferred downstream.

Organise your corpus into:
    data/raw_documents/
    ├── verified_internal/    → TrustLevel.VERIFIED_INTERNAL
    ├── scraped_external/     → TrustLevel.SCRAPED_EXTERNAL
    └── user_submitted/       → TrustLevel.USER_SUBMITTED

Files outside these subfolders get TrustLevel.UNKNOWN.

EmbeddingEngine and FaissVectorStore are imported inside
ingest_and_build_index() rather than at module top so that the trust-tagging
and chunking helpers remain importable without sentence-transformers / faiss
installed (useful for unit tests and CI smoke checks).
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from src.common.schemas import DocumentChunk, SourceType, TrustLevel
from src.storage_retrieval.chunker import chunk_text

logger = logging.getLogger(__name__)

TRUST_DIR_MAP: dict[str, TrustLevel] = {
    "verified_internal": TrustLevel.VERIFIED_INTERNAL,
    "scraped_external":  TrustLevel.SCRAPED_EXTERNAL,
    "user_submitted":    TrustLevel.USER_SUBMITTED,
}


def infer_trust_level(file_path: Path, raw_root: Path) -> TrustLevel:
    try:
        parts = file_path.relative_to(raw_root).parts
    except ValueError:
        return TrustLevel.UNKNOWN
    return TRUST_DIR_MAP.get(parts[0] if parts else "", TrustLevel.UNKNOWN)


def load_documents_from_dir(raw_root: str | Path) -> list[tuple[Path, str]]:
    raw_root = Path(raw_root)
    if not raw_root.exists():
        raise FileNotFoundError(
            f"{raw_root} not found. Create it and add .txt/.md files under "
            f"subfolders: {list(TRUST_DIR_MAP.keys())}"
        )
    files = sorted(raw_root.rglob("*.txt")) + sorted(raw_root.rglob("*.md"))
    if not files:
        logger.warning("No .txt/.md files found under %s", raw_root)
    return [(f, f.read_text(encoding="utf-8")) for f in files]


def build_chunks_from_documents(
    documents: list[tuple[Path, str]],
    raw_root: str | Path,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[DocumentChunk]:
    raw_root = Path(raw_root)
    chunks: list[DocumentChunk] = []
    for file_path, text in documents:
        trust = infer_trust_level(file_path, raw_root)
        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    text=piece,
                    source_type=SourceType.DOCUMENT,
                    trust_level=trust,
                    source_path=str(file_path),
                )
            )
    logger.info("Built %d chunks from %d documents.", len(chunks), len(documents))
    return chunks


def ingest_and_build_index(
    raw_documents_dir: str | Path,
    output_index_dir:  str | Path,
    embedding_engine=None,
    chunk_size: int = 500,
    overlap:    int = 50,
):
    """Full pipeline. Returns the in-memory FaissVectorStore."""
    from src.storage_retrieval.embedding_engine import EmbeddingEngine
    from src.storage_retrieval.vector_store     import FaissVectorStore

    engine = embedding_engine or EmbeddingEngine()
    docs   = load_documents_from_dir(raw_documents_dir)
    chunks = build_chunks_from_documents(docs, raw_documents_dir, chunk_size, overlap)

    if not chunks:
        raise RuntimeError("No chunks produced — check raw_documents_dir for .txt/.md files.")

    embeddings = engine.encode([c.text for c in chunks])
    for chunk, emb in zip(chunks, embeddings):
        chunk.embedding = emb

    store = FaissVectorStore(dimension=engine.dimension)
    store.add(chunks)
    store.save(output_index_dir)
    return store
