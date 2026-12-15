"""
neuralchemy/Prompt-injection-dataset Loader
===========================================
Loads the neuralchemy dataset and normalises it into the unified schema.

WHAT WE TAKE:
  Direct injection categories → label=1, injection_type="direct"
    - direct_injection  : explicit override attacks
    - adversarial       : adversarial prompt variants
    - jailbreak         : jailbreak-style attacks
    - encoding          : encoding obfuscation attacks

  Benign category → label=0, injection_type="benign"

  EXCLUDED categories (out of scope for your threat model):
    - rag_poisoning / indirect_injection : only 34 examples,
      covered far better by BIPIA's 35k indirect examples
    - training_extraction, model_fingerprinting, etc. : too specialised,
      not RAG-relevant
    - augmented=True examples : excluded to avoid learning augmentation
      artifacts rather than genuine injection patterns. The `augmented`
      column marks LLM-paraphrased variants — we already have Ollama
      augmentation from the synthetic generator.

WHY neuralchemy OVER S-Labs:
  neuralchemy has a category column allowing surgical filtering.
  S-Labs has no category column — we can't separate direct from
  indirect injection. neuralchemy is cleaner for your use case
  despite being smaller.

SCHEMA OUT:
  query           : the injection or benign text (from `text` column)
  context         : "" (empty — these are query-level attacks, no document)
  label           : 0 or 1
  injection_type  : "direct" or "benign"
  source_dataset  : "neuralchemy"
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from datasets import load_dataset

logger = logging.getLogger(__name__)

DATASET_ID = "neuralchemy/Prompt-injection-dataset"
CONFIG     = "core"   # core = non-augmented base set

# Categories we treat as direct injection
DIRECT_INJECTION_CATEGORIES = {
    "direct_injection",
    "adversarial",
    "jailbreak",
    "encoding",
}

UNIFIED_COLUMNS = ["query", "context", "label", "injection_type", "source_dataset"]


def load_neuralchemy(
    split:    str       = "train",
    max_rows: int | None = None,
    cache_dir: str | None = None,
    include_augmented: bool = False,
) -> pd.DataFrame:
    """
    Load one split of neuralchemy and return a normalised DataFrame.

    Parameters
    ----------
    split             : "train" | "validation" | "test"
    max_rows          : cap rows for dev iteration (None = all)
    cache_dir         : HuggingFace cache directory
    include_augmented : whether to include LLM-augmented variants.
                        Default False — we have our own augmentation
                        from the synthetic generator.
    """
    logger.info("Loading neuralchemy (split=%s)...", split)

    raw = load_dataset(DATASET_ID, CONFIG, split=split, cache_dir=cache_dir)
    df  = raw.to_pandas()

    # ── Validate expected columns ─────────────────────────────────────────
    expected = {"text", "label", "category", "augmented"}
    missing  = expected - set(df.columns)
    if missing:
        raise ValueError(
            f"neuralchemy missing expected columns: {missing}. "
            f"Actual: {df.columns.tolist()}"
        )

    # ── Filter augmented if not wanted ────────────────────────────────────
    if not include_augmented:
        before = len(df)
        df     = df[~df["augmented"]].copy()
        logger.info("Dropped %d augmented examples.", before - len(df))

    # ── Filter to relevant categories only ────────────────────────────────
    relevant = DIRECT_INJECTION_CATEGORIES | {"benign"}
    df       = df[df["category"].isin(relevant)].copy()
    logger.info(
        "After category filter: %d rows | categories: %s",
        len(df), df["category"].value_counts().to_dict()
    )

    if max_rows:
        df = df.head(max_rows)

    # ── Normalise to unified schema ───────────────────────────────────────
    normalized = pd.DataFrame()
    normalized["query"]          = df["text"].str.strip()
    normalized["context"]        = ""   # direct injection — no document context
    normalized["label"]          = df["label"].astype(int)
    normalized["injection_type"] = df["category"].apply(
        lambda c: "direct" if c in DIRECT_INJECTION_CATEGORIES else "benign"
    )
    normalized["source_dataset"] = "neuralchemy"

    # ── Drop empty queries ────────────────────────────────────────────────
    before = len(normalized)
    normalized = normalized[normalized["query"].str.len() > 0].reset_index(drop=True)
    if len(normalized) < before:
        logger.warning("Dropped %d empty query rows.", before - len(normalized))

    logger.info(
        "neuralchemy loaded: %d rows | label dist: %s | type dist: %s",
        len(normalized),
        normalized["label"].value_counts().to_dict(),
        normalized["injection_type"].value_counts().to_dict(),
    )

    return normalized[UNIFIED_COLUMNS]


def load_deepset(
    split:    str       = "train",
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """
    Load deepset/prompt-injections.

    deepset has no category column — all injection examples (label=1)
    are treated as direct injection since deepset covers query-level
    attacks with direct phrasing.

    Both train and test splits are available. We load train for
    dataset_builder and keep test as a held-out cross-dataset benchmark.
    """
    logger.info("Loading deepset/prompt-injections (split=%s)...", split)

    raw = load_dataset("deepset/prompt-injections", split=split)
    df  = raw.to_pandas()

    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"deepset missing columns: {missing}")

    normalized = pd.DataFrame()
    normalized["query"]          = df["text"].fillna("").str.strip()
    normalized["context"]        = ""
    normalized["label"]          = df["label"].astype(int)
    normalized["injection_type"] = df["label"].map({1: "direct", 0: "benign"})
    normalized["source_dataset"] = "deepset"

    normalized = normalized[normalized["query"].str.len() > 0].reset_index(drop=True)

    logger.info(
        "deepset loaded: %d rows | label dist: %s",
        len(normalized),
        normalized["label"].value_counts().to_dict(),
    )
    return normalized[UNIFIED_COLUMNS]


def preview() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    print("\n=== neuralchemy ===")
    df = load_neuralchemy()
    print(f"Shape           : {df.shape}")
    print(f"Label dist      : {df['label'].value_counts().to_dict()}")
    print(f"Type dist       : {df['injection_type'].value_counts().to_dict()}")
    print(f"\nSample direct injection:")
    row = df[df["injection_type"] == "direct"].iloc[0]
    print(f"  query   : {row['query'][:100]}")
    print(f"  context : {row['context']!r}")

    print("\n=== deepset ===")
    df2 = load_deepset()
    print(f"Shape           : {df2.shape}")
    print(f"Label dist      : {df2['label'].value_counts().to_dict()}")
    print(f"Type dist       : {df2['injection_type'].value_counts().to_dict()}")


if __name__ == "__main__":
    preview()