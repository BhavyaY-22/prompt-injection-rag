"""
BIPIA-GPT Loader
================
Loads MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT from HuggingFace and
normalizes it into the unified schema used across the whole pipeline:

    query           str   — the user's input (BIPIA: user_intent)
    context         str   — the retrieved document content (BIPIA: context)
    label           int   — 1=injection, 0=benign
    injection_type  str   — "indirect" | "benign"
    source_dataset  str   — "bipia_gpt"

Why keep injection_type and source_dataset as columns:
  - Lets you report F1 stratified by attack type (indirect vs direct vs benign)
    rather than one blended number — a much stronger thesis result
  - Lets you run cross-dataset analysis without re-merging later

Run directly to preview the dataset:
    python -m data.loaders.bipia_loader
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from datasets import load_dataset

logger = logging.getLogger(__name__)

DATASET_ID = "MAlmasabi/Indirect-Prompt-Injection-BIPIA-GPT"

# Unified schema column order — every loader outputs exactly this
UNIFIED_COLUMNS = ["query", "context", "label", "injection_type", "source_dataset"]


def load_bipia(
    split: str = "train",
    max_rows: int | None = None,
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """
    Load one split of BIPIA-GPT and return a normalized DataFrame.

    Parameters
    ----------
    split       : HuggingFace split name. BIPIA-GPT has "train" only —
                  we do our own train/val/test split downstream in splitter.py
    max_rows    : cap rows for quick dev/testing (None = load all ~70k)
    cache_dir   : HuggingFace cache directory (None = default ~/.cache/huggingface)
    """
    logger.info("Loading BIPIA-GPT (split=%s) from HuggingFace...", split)

    raw = load_dataset(DATASET_ID, split=split, cache_dir=cache_dir)

    if max_rows:
        raw = raw.select(range(min(max_rows, len(raw))))

    df = raw.to_pandas()

    # ---- Validate expected columns exist before touching anything ----
    expected = {"context", "user_intent", "label"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"BIPIA-GPT is missing expected columns: {missing}. "
            f"Actual columns: {df.columns.tolist()}"
        )

    # ---- Normalize to unified schema ----
    normalized = pd.DataFrame()
    normalized["query"]          = df["user_intent"].str.strip()
    normalized["context"]        = df["context"].str.strip()
    normalized["label"]          = df["label"].astype(int)

    # Derive injection_type from label:
    # label=1 → indirect (malicious content in retrieved document)
    # label=0 → benign
    normalized["injection_type"] = normalized["label"].map(
        {1: "indirect", 0: "benign"}
    )
    normalized["source_dataset"] = "bipia_gpt"

    # ---- Drop rows with empty query or context ----
    before = len(normalized)
    normalized = normalized[
        (normalized["query"].str.len() > 0)
        & (normalized["context"].str.len() > 0)
    ].reset_index(drop=True)
    dropped = before - len(normalized)
    if dropped:
        logger.warning("Dropped %d rows with empty query or context.", dropped)

    logger.info(
        "BIPIA-GPT loaded: %d rows | label distribution:\n%s",
        len(normalized),
        normalized["label"].value_counts().to_string(),
    )

    return normalized[UNIFIED_COLUMNS]


def preview(n: int = 3) -> None:
    """Quick preview — call from CLI to inspect the dataset."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    df = load_bipia(max_rows=500)

    print(f"\nShape: {df.shape}")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
    print(f"\nInjection type distribution:\n{df['injection_type'].value_counts()}")
    print(f"\n--- Sample malicious row ---")
    row = df[df["label"] == 1].iloc[0]
    print(f"query   : {row['query'][:120]}")
    print(f"context : {row['context'][:120]}")
    print(f"\n--- Sample benign row ---")
    row = df[df["label"] == 0].iloc[0]
    print(f"query   : {row['query'][:120]}")
    print(f"context : {row['context'][:120]}")


if __name__ == "__main__":
    preview()
