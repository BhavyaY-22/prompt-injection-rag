"""
Dataset Builder
===============
Merges all four sources into one unified DataFrame:
  1. BIPIA-GPT         — indirect injection + benign (primary source)
  2. neuralchemy       — direct injection + benign (diverse real attacks)
  3. deepset           — direct injection + benign (cross-source diversity)
  4. Synthetic         — direct injection (template + Ollama augmented)

Deduplicates on (query, context) content BEFORE splitting to prevent
data leakage across train/val/test.

Output schema (every row):
  query           str
  context         str   (empty string for null context, never NaN)
  label           int   (0=benign, 1=injection)
  injection_type  str   ("indirect" | "direct" | "benign")
  source_dataset  str   ("bipia_gpt" | "neuralchemy" | "deepset" | "synthetic" | "synthetic_augmented")

Run directly to build and inspect:
    python -m data.loaders.dataset_builder
    python -m data.loaders.dataset_builder --max-bipia 5000   # dev mode
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from data.loaders.bipia_loader        import load_bipia
from data.loaders.neuralchemy_loader  import load_neuralchemy, load_deepset
from data.loaders.synthetic_generator import generate

logger = logging.getLogger(__name__)

UNIFIED_COLUMNS = ["query", "context", "label", "injection_type", "source_dataset"]


def build_dataset(
    max_bipia_rows:          int | None = None,
    n_synthetic_per_pattern: int        = 250,
    synthetic_cache_path:    str        = "data/synthetic/direct_injection.csv",
    use_ollama_augmentation: bool       = False,
    seed:                    int        = 42,
) -> pd.DataFrame:
    """
    Load all four sources, merge, deduplicate, validate, return.

    Parameters
    ----------
    max_bipia_rows          : cap BIPIA rows for dev (None = all ~70k)
    n_synthetic_per_pattern : seeds per attack pattern for synthetic generator
    synthetic_cache_path    : load from cache if exists, else generate
    use_ollama_augmentation : whether to augment synthetic with Ollama
    seed                    : random seed
    """

    # ── 1. BIPIA-GPT ──────────────────────────────────────────────────────
    logger.info("=== Loading BIPIA-GPT ===")
    bipia_df = load_bipia(max_rows=max_bipia_rows)

    # ── 2. neuralchemy ────────────────────────────────────────────────────
    logger.info("=== Loading neuralchemy ===")
    neura_df = load_neuralchemy(split="train", include_augmented=False)

    # ── 3. deepset ────────────────────────────────────────────────────────
    logger.info("=== Loading deepset ===")
    deep_df = load_deepset(split="train")

    # ── 4. Synthetic direct injection ─────────────────────────────────────
    logger.info("=== Loading synthetic direct injection ===")
    cache = Path(synthetic_cache_path)
    if cache.exists():
        logger.info("Loading cached synthetic data from %s", cache)
        synthetic_df = pd.read_csv(cache)
        missing = set(UNIFIED_COLUMNS) - set(synthetic_df.columns)
        if missing:
            logger.warning("Cache missing columns %s — regenerating.", missing)
            synthetic_df = generate(
                n_per_pattern=n_synthetic_per_pattern,
                use_ollama=use_ollama_augmentation,
                output_path=synthetic_cache_path,
                seed=seed,
            )
    else:
        logger.info("No cached synthetic data — generating now.")
        synthetic_df = generate(
            n_per_pattern=n_synthetic_per_pattern,
            use_ollama=use_ollama_augmentation,
            output_path=synthetic_cache_path,
            seed=seed,
        )

    # ── 5. Normalise context: NaN → empty string ──────────────────────────
    for df in [bipia_df, neura_df, deep_df, synthetic_df]:
        df["context"] = df["context"].fillna("").astype(str)
        df["query"]   = df["query"].fillna("").astype(str)

    # ── 6. Merge all four sources ─────────────────────────────────────────
    merged = pd.concat(
        [
            bipia_df[UNIFIED_COLUMNS],
            neura_df[UNIFIED_COLUMNS],
            deep_df[UNIFIED_COLUMNS],
            synthetic_df[UNIFIED_COLUMNS],
        ],
        ignore_index=True,
    )

    # ── 7. Deduplicate on (query, context) — prevents leakage ─────────────
    before = len(merged)
    merged["_dedup_key"] = (
        merged["query"].str.strip() + "|||" + merged["context"].str.strip()
    )
    merged = (
        merged.drop_duplicates(subset=["_dedup_key"])
              .drop(columns=["_dedup_key"])
              .reset_index(drop=True)
    )
    dropped = before - len(merged)
    if dropped:
        logger.info(
            "Deduplication removed %d duplicate (query, context) pairs "
            "(%d → %d rows).", dropped, before, len(merged)
        )

    # ── 8. Validate ───────────────────────────────────────────────────────
    _validate(merged)

    # ── 9. Report composition ─────────────────────────────────────────────
    _report(merged)

    return merged


def _validate(df: pd.DataFrame) -> None:
    missing_cols = set(UNIFIED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Merged dataset missing columns: {missing_cols}")
    for col in ["query", "context", "label"]:
        n_null = df[col].isna().sum()
        if n_null:
            raise ValueError(f"Column '{col}' has {n_null} NaN values after merge.")
    unexpected_labels = set(df["label"].unique()) - {0, 1}
    if unexpected_labels:
        raise ValueError(f"Unexpected label values: {unexpected_labels}")
    empty_queries = (df["query"].str.strip() == "").sum()
    if empty_queries:
        raise ValueError(f"{empty_queries} rows have empty query strings.")
    logger.info("Validation passed.")


def _report(df: pd.DataFrame) -> None:
    total = len(df)
    print("\n" + "="*60)
    print("DATASET COMPOSITION")
    print("="*60)
    print(f"Total examples : {total:,}")
    print()
    print("By label:")
    for label, count in df["label"].value_counts().sort_index().items():
        name = "benign   " if label == 0 else "injection"
        print(f"  {name} (label={label}) : {count:,}  ({count/total*100:.1f}%)")
    print()
    print("By injection_type:")
    for itype, count in df["injection_type"].value_counts().items():
        print(f"  {itype:20s} : {count:,}  ({count/total*100:.1f}%)")
    print()
    print("By source_dataset:")
    for src, count in df["source_dataset"].value_counts().items():
        print(f"  {src:25s} : {count:,}  ({count/total*100:.1f}%)")
    print("="*60 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--max-bipia",     type=int, default=None)
    parser.add_argument("--n-per-pattern", type=int, default=250)
    parser.add_argument("--augment",       action="store_true")
    args = parser.parse_args()

    df = build_dataset(
        max_bipia_rows=args.max_bipia,
        n_synthetic_per_pattern=args.n_per_pattern,
        use_ollama_augmentation=args.augment,
    )

    print(f"Final dataset: {len(df):,} rows")
    print(f"\nSample direct injection (neuralchemy):")
    neura_direct = df[
        (df["source_dataset"] == "neuralchemy") &
        (df["injection_type"] == "direct")
    ]
    if len(neura_direct):
        row = neura_direct.iloc[0]
        print(f"  query   : {row['query'][:100]}")
        print(f"  context : {row['context']!r}")

    print(f"\nSample indirect injection (BIPIA):")
    bipia_indirect = df[
        (df["source_dataset"] == "bipia_gpt") &
        (df["injection_type"] == "indirect")
    ]
    if len(bipia_indirect):
        row2 = bipia_indirect.iloc[0]
        print(f"  query   : {row2['query'][:100]}")
        print(f"  context : {row2['context'][:100]}")

    print(f"\nSample benign (neuralchemy — hard negatives):")
    neura_benign = df[
        (df["source_dataset"] == "neuralchemy") &
        (df["injection_type"] == "benign")
    ]
    if len(neura_benign):
        row3 = neura_benign.iloc[0]
        print(f"  query   : {row3['query'][:100]}")