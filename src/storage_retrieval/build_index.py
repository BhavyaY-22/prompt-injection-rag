"""
CLI: build the Layer 1 FAISS index from raw_documents/.

Usage:
    python -m src.storage_retrieval.build_index
    python -m src.storage_retrieval.build_index --input data/raw_documents --output data/processed/index
"""
from __future__ import annotations
import argparse, logging
from src.common.config import load_config, resolve_path
from src.storage_retrieval.embedding_engine import EmbeddingEngine
from src.storage_retrieval.ingestion import ingest_and_build_index

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Layer 1 FAISS index.")
    parser.add_argument("--input",      default=None)
    parser.add_argument("--output",     default=None)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap",    type=int, default=50)
    parser.add_argument("--config",     default=None)
    args = parser.parse_args()

    cfg     = load_config(args.config)
    raw_dir = resolve_path(args.input  or cfg.raw_documents_dir)
    out_dir = resolve_path(args.output or cfg.storage.index_dir)

    logger.info("Raw documents : %s", raw_dir)
    logger.info("Output index  : %s", out_dir)

    engine = EmbeddingEngine(cfg.storage.embedding)
    store  = ingest_and_build_index(raw_dir, out_dir, engine, args.chunk_size, args.overlap)
    logger.info("Done — index contains %d vectors.", store.size)


if __name__ == "__main__":
    main()
