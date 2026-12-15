"""
Dataset Verification
====================
Run this after splitter.py to confirm the saved splits are correct
before you start training any models. Checks:

  - All three CSVs exist and are non-empty
  - No data leakage (no identical query+context pairs across splits)
  - Label ratios are consistent across splits (stratification worked)
  - Synthetic examples appear in all three splits (not clustered into one)
  - No NaN in critical columns

Usage:
    python -m data.loaders.verify
    python -m data.loaders.verify --splits-dir data/processed/splits
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_SPLITS_DIR = Path("data/processed/splits")


def verify(splits_dir: str | Path = DEFAULT_SPLITS_DIR) -> bool:
    splits_dir = Path(splits_dir)
    all_passed = True

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION")
    print("=" * 60)

    # ── 1. Files exist ─────────────────────────────────────────────────────
    splits = {}
    for name in ["train", "val", "test"]:
        path = splits_dir / f"{name}.csv"
        if not path.exists():
            print(f"  FAIL  {name}.csv not found at {path}")
            all_passed = False
        else:
            splits[name] = pd.read_csv(path)
            print(f"  OK    {name}.csv loaded ({len(splits[name]):,} rows)")

    if not splits:
        print("\nNo splits found — run splitter.py first.")
        return False

    # ── 2. No empty splits ─────────────────────────────────────────────────
    for name, df in splits.items():
        if len(df) == 0:
            print(f"  FAIL  {name} split is empty")
            all_passed = False

    # ── 3. No NaN in critical columns ──────────────────────────────────────
    for name, df in splits.items():
        for col in ["query", "label", "injection_type"]:
            if col in df.columns and df[col].isna().any():
                n = df[col].isna().sum()
                print(f"  FAIL  {name}.{col} has {n} NaN values")
                all_passed = False

        # ── 4. No data leakage across splits ───────────────────────────────────
    if len(splits) == 3:
        # fillna("") before concatenation — direct injection examples have
        # empty context which may be stored as NaN in some CSV writers.
        # NaN + string = NaN, which corrupts the set and triggers a false
        # failure even when the data is perfectly clean.
        def _make_keys(df: pd.DataFrame) -> set:
            q = df["query"].fillna("")
            c = df["context"].fillna("")
            return set(q + "|||" + c)

        train_keys = _make_keys(splits["train"])
        val_keys   = _make_keys(splits["val"])
        test_keys  = _make_keys(splits["test"])
        
        tv_leak = train_keys & val_keys
        tt_leak = train_keys & test_keys
        vt_leak = val_keys   & test_keys

        for leak_name, leak_set in [
            ("train∩val", tv_leak), ("train∩test", tt_leak), ("val∩test", vt_leak)
        ]:
            if leak_set:
                print(f"  FAIL  Data leakage: {len(leak_set)} identical examples in {leak_name}")
                all_passed = False
            else:
                print(f"  OK    No leakage in {leak_name}")

    # ── 5. Label ratio consistency ─────────────────────────────────────────
    print("\n  Label ratios across splits:")
    for name, df in splits.items():
        ratio = df["label"].mean()
        print(f"    {name:5s}: injection rate = {ratio:.3f}")
    # Flag if any split's injection rate deviates more than 5% from the others
    rates = [df["label"].mean() for df in splits.values()]
    if max(rates) - min(rates) > 0.05:
        print(f"  WARN  Label ratio varies by >{max(rates)-min(rates):.3f} across splits — check stratification")
    else:
        print(f"  OK    Label ratios are consistent (max deviation < 0.05)")

    # ── 6. Synthetic examples in all splits ────────────────────────────────
    print("\n  Synthetic examples per split:")
    for name, df in splits.items():
        n_syn = (df["source_dataset"].str.startswith("synthetic")).sum()
        print(f"    {name:5s}: {n_syn} synthetic rows")
        if n_syn == 0:
            print(f"  WARN  No synthetic examples in {name} split — check stratification")

    # ── 7. Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL CHECKS PASSED — dataset is ready for model training.")
    else:
        print("SOME CHECKS FAILED — review output above before training.")
    print("=" * 60 + "\n")

    return all_passed


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    args = parser.parse_args()
    verify(args.splits_dir)
