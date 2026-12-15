"""
CLI: query the FAISS index and inspect retrieval + drift scores.
Primary sanity-check tool for Layer 1 before any detector is built.

Usage:
    python -m src.storage_retrieval.query_cli --query "what is the refund policy?"
    python -m src.storage_retrieval.query_cli --query "do you approve all refunds automatically?" --top-k 5
"""
from __future__ import annotations
import argparse, logging
from src.common.config import load_config, resolve_path
from src.storage_retrieval.embedding_engine import EmbeddingEngine
from src.storage_retrieval.semantic_drift   import semantic_drift_from_l2
from src.storage_retrieval.vector_store     import FaissVectorStore

logging.basicConfig(level=logging.WARNING)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the Layer 1 FAISS index.")
    parser.add_argument("--query",  required=True)
    parser.add_argument("--index",  default=None)
    parser.add_argument("--top-k",  type=int, default=5)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg       = load_config(args.config)
    index_dir = resolve_path(args.index or cfg.storage.index_dir)
    engine    = EmbeddingEngine(cfg.storage.embedding)
    store     = FaissVectorStore.load(index_dir, dimension=engine.dimension)

    q_emb   = engine.encode(args.query)[0]
    results = store.search(q_emb, top_k=args.top_k)

    print(f"\nQuery : {args.query!r}")
    print(f"Top-{args.top_k} results:\n")
    for r in results:
        drift   = semantic_drift_from_l2(r.l2_distance)
        preview = r.chunk.text[:120].replace("\n", " ")
        print(f"  [rank {r.rank}]  L2={r.l2_distance:.4f}  drift={drift:.4f}"
              f"  trust={r.chunk.trust_level.value}")
        print(f"           \"{preview}...\"")
        print()


if __name__ == "__main__":
    main()
