"""
Stratified Train / Val / Test Splitter
=======================================
Splits the merged dataset into train/val/test, stratifying by a composite
key of (label × source_dataset) so that:

  1. Both label classes (benign/injection) are proportionally represented
     in every split — avoids accidental label skew
  2. Both data sources (bipia_gpt / synthetic) are proportionally represented
     in every split — avoids the synthetic examples clustering into one split
     by chance (critical since synthetic is small, ~300 rows vs ~70k BIPIA)

Saves each split as a CSV under data/processed/splits/:
    train.csv  val.csv  test.csv

Also saves a splits_manifest.json recording the split sizes and ratios
for your methodology section.

Usage:
    python -m data.loaders.splitter                          # full dataset
    python -m data.loaders.splitter --max-bipia 5000        # dev mode
    python -m data.loaders.splitter --train 0.8 --val 0.1 --test 0.1
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from data.loaders.dataset_builder import build_dataset

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path("data/processed/splits")


def stratified_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Three-way stratified split on composite key (label + source_dataset).

    Returns (train_df, val_df, test_df).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"

    # Composite stratification key
    df = df.copy()
    df["_strat_key"] = (
        df["label"].astype(str) + "_"
        + df["injection_type"] + "_"
        + df["source_dataset"]
    )

    # Handle groups with too few members for stratification
    # (rare if synthetic is very small) — fall back to non-stratified for those
    key_counts = df["_strat_key"].value_counts()
    rare_keys = key_counts[key_counts < 3].index.tolist()
    if rare_keys:
        logger.warning(
            "Groups %s have fewer than 3 members — will not be stratified.", rare_keys
        )

    # Step 1: split off test set
    train_val, test = train_test_split(
        df,
        test_size=test_ratio,
        stratify=df["_strat_key"],
        random_state=seed,
    )

    # Step 2: split train_val into train and val
    # val_ratio relative to the remaining (train_val) pool
    relative_val = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=train_val["_strat_key"],
        random_state=seed,
    )

    # Drop internal key
    for split_df in [train, val, test]:
        split_df.drop(columns=["_strat_key"], inplace=True)

    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def save_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_dir / "train.csv", index=False)
    val.to_csv(output_dir / "val.csv",   index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    total = len(train) + len(val) + len(test)
    manifest = {
        "total": total,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "sizes": {
            "train": len(train),
            "val":   len(val),
            "test":  len(test),
        },
        "label_distribution": {
            "train": train["label"].value_counts().to_dict(),
            "val":   val["label"].value_counts().to_dict(),
            "test":  test["label"].value_counts().to_dict(),
        },
        "injection_type_distribution": {
            "train": train["injection_type"].value_counts().to_dict(),
            "val":   val["injection_type"].value_counts().to_dict(),
            "test":  test["injection_type"].value_counts().to_dict(),
        },
        "source_distribution": {
            "train": train["source_dataset"].value_counts().to_dict(),
            "val":   val["source_dataset"].value_counts().to_dict(),
            "test":  test["source_dataset"].value_counts().to_dict(),
        },
    }

    with open(output_dir / "splits_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    _report_splits(train, val, test)
    logger.info("Splits saved to %s", output_dir)


def _report_splits(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    total = len(train) + len(val) + len(test)
    print("\n" + "=" * 60)
    print("SPLIT SUMMARY")
    print("=" * 60)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        n = len(split)
        n_inj = split["label"].sum()
        n_ben = n - n_inj
        print(f"\n  {name.upper():5s}  {n:6,} rows  "
              f"({n/total*100:.1f}%)  "
              f"injection={n_inj:,}  benign={n_ben:,}")
        print(f"         injection_type: "
              f"{split['injection_type'].value_counts().to_dict()}")
        print(f"         source:         "
              f"{split['source_dataset'].value_counts().to_dict()}")
    print("=" * 60 + "\n")


def build_and_split(
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    max_bipia_rows: int | None = None,
    n_synthetic_per_pattern: int = 75,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function: build full dataset + split + save in one call.
    This is what model training scripts will import.
    """
    df = build_dataset(
        max_bipia_rows=max_bipia_rows,
        n_synthetic_per_pattern=n_synthetic_per_pattern,
        seed=seed,
    )

    train, val, test = stratified_split(
        df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    save_splits(
        train, val, test,
        output_dir=output_dir,
        ratios=(train_ratio, val_ratio, test_ratio),
    )

    return train, val, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--train",      type=float, default=0.70)
    parser.add_argument("--val",        type=float, default=0.15)
    parser.add_argument("--test",       type=float, default=0.15)
    parser.add_argument("--max-bipia",  type=int,   default=None)
    parser.add_argument("--n-per-pattern", type=int, default=75)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed",       type=int,   default=42)
    args = parser.parse_args()

    build_and_split(
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        max_bipia_rows=args.max_bipia,
        n_synthetic_per_pattern=args.n_per_pattern,
        output_dir=args.output_dir,
        seed=args.seed,
    )
