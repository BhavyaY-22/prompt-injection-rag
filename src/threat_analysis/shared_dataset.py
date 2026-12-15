"""
shared_dataset.py — Layer 2 data loader used by all three models.

Loads train/val/test CSVs, creates the text feature each model consumes,
and exposes a label encoder so every model works with the same integer
class mapping:
    0 → benign
    1 → indirect injection
    2 → direct injection

WHY THREE CLASSES not binary:
  Binary (0=benign, 1=any injection) would hide the per-class performance
  difference between indirect and direct injection. Three-class lets you
  report F1 per attack type in your results chapter — the key finding that
  justifies having both dataset sources.

TEXT FEATURE:
  Each model receives `query + " [SEP] " + context` as a single string.
  This is the simplest representation that exposes both the query signal
  (direct injection) and the document signal (indirect injection) to the
  model. The BiLSTM and DistilBERT models in later steps can process these
  differently internally, but they all receive the same raw string.
  Empty context (direct injection examples where context="") becomes just
  the query — `[SEP]` is not appended for empty strings.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ── Label mapping ─────────────────────────────────────────────────────────────
# Fixed order so every model, every run, every future reader sees the same map.
LABEL_MAP: dict[str, int] = {
    "benign":   0,
    "indirect": 1,
    "direct":   2,
}
INT_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_MAP.items()}
SEP_TOKEN = " [SEP] "


def _build_text_feature(df: pd.DataFrame) -> pd.Series:
    """
    Combine query and context into one string per row.
    Direct injection examples (context="") get query only — no trailing SEP.
    """
    has_context = df["context"].str.strip() != ""
    return df["query"].where(~has_context, df["query"] + SEP_TOKEN + df["context"])


def _map_labels(df: pd.DataFrame) -> np.ndarray:
    """
    Map injection_type column to integer class labels using LABEL_MAP.
    Raises clearly if an unknown injection_type appears — better than a
    silent NaN that corrupts training.
    """
    unknown = set(df["injection_type"].unique()) - set(LABEL_MAP.keys())
    if unknown:
        raise ValueError(
            f"Unknown injection_type values: {unknown}. "
            f"Expected one of {list(LABEL_MAP.keys())}."
        )
    return df["injection_type"].map(LABEL_MAP).to_numpy(dtype=np.int64)


def load_splits(
    splits_dir: str | Path = "data/processed/splits",
) -> tuple[
    tuple[np.ndarray, np.ndarray],   # (X_train, y_train)
    tuple[np.ndarray, np.ndarray],   # (X_val,   y_val)
    tuple[np.ndarray, np.ndarray],   # (X_test,  y_test)
]:
    """
    Load train/val/test CSVs and return (X, y) tuples.

    X arrays are numpy arrays of strings (text features).
    y arrays are numpy int64 arrays using LABEL_MAP encoding.

    Returns raw strings — each model applies its own vectorisation
    (TF-IDF, token embeddings) rather than sharing one representation.
    This is intentional: it keeps the feature-extraction step inside each
    model file so the comparison ladder is clean.
    """
    splits_dir = Path(splits_dir)
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for name in ("train", "val", "test"):
        path = splits_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run:\n"
                f"  python -m data.loaders.splitter\n"
                f"before training any model."
            )
        df = pd.read_csv(path)
        df["context"] = df["context"].fillna("")
        df["query"]   = df["query"].fillna("")

        X = _build_text_feature(df).to_numpy()
        y = _map_labels(df)

        splits[name] = (X, y)
        logger.info(
            "Loaded %s: %d rows | class dist: %s",
            name, len(df),
            {INT_TO_LABEL[i]: int((y == i).sum()) for i in range(3)},
        )

    return splits["train"], splits["val"], splits["test"]


def class_distribution(y: np.ndarray) -> dict[str, int]:
    """Convenience: returns {class_name: count} for a y array."""
    return {INT_TO_LABEL[i]: int((y == i).sum()) for i in range(3)}


def preview(splits_dir: str = "data/processed/splits") -> None:
    """Quick CLI preview of the three splits."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    (X_tr, y_tr), (X_v, y_v), (X_te, y_te) = load_splits(splits_dir)

    for name, X, y in [("train", X_tr, y_tr), ("val", X_v, y_v), ("test", X_te, y_te)]:
        print(f"\n{name.upper()} — {len(X):,} rows")
        for cls, count in class_distribution(y).items():
            print(f"  {cls:10s}: {count:6,}  ({count/len(y)*100:.1f}%)")
        print(f"  sample text: {X[0][:120]!r}")


if __name__ == "__main__":
    preview()