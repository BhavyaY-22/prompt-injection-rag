"""
evaluate.py — shared evaluation harness for all three Layer 2 models.

Every model calls evaluate() with the same interface and gets back the
same metrics dict. This is what makes the comparison ladder valid —
identical evaluation for every model so results are directly comparable.

METRICS REPORTED:
  Per-class F1, precision, recall for each of the three classes
  (benign / indirect / direct) plus macro and weighted averages.
  Macro-F1 is the primary metric — same as the HPO objective.

  Also reports confusion matrix and a simple latency estimate so your
  thesis results table can include inference-time overhead.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.threat_analysis.shared_dataset import INT_TO_LABEL, LABEL_MAP

logger = logging.getLogger(__name__)

CLASSES = [INT_TO_LABEL[i] for i in range(len(LABEL_MAP))]   # ["benign","indirect","direct"]


def evaluate(
    model_name:  str,
    y_true:      np.ndarray,
    y_pred:      np.ndarray,
    y_prob:      np.ndarray | None = None,    # shape (n, 3) — optional for ROC
    split_name:  str = "test",
    output_dir:  str | Path | None = None,
    latency_ms:  float | None = None,
) -> dict[str, Any]:
    """
    Compute and return a full metrics dict. Optionally saves to output_dir.

    Parameters
    ----------
    model_name   : "tfidf_lr" | "random_forest" | "bilstm"
    y_true       : ground-truth integer labels
    y_pred       : predicted integer labels
    y_prob       : predicted probabilities (n, 3) — used for per-class AUC later
    split_name   : "val" or "test" — recorded in the output for traceability
    output_dir   : if provided, saves metrics as JSON and confusion matrix as CSV
    latency_ms   : average inference latency per example in milliseconds
    """
    # ── Per-class metrics ─────────────────────────────────────────────────────
    f1_per_class        = f1_score(y_true, y_pred, average=None,        labels=[0,1,2], zero_division=0)
    precision_per_class = precision_score(y_true, y_pred, average=None, labels=[0,1,2], zero_division=0)
    recall_per_class    = recall_score(y_true, y_pred, average=None,    labels=[0,1,2], zero_division=0)

    macro_f1    = f1_score(y_true, y_pred, average="macro",    zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    accuracy    = float((y_true == y_pred).mean())

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # False positive rate on benign class — how often the model wrongly flags
    # a legitimate query as injection. Critical for a security detector:
    # a high FPR makes the system unusable in production regardless of recall.
    # FPR = FP / (FP + TN) = benign examples predicted as any injection class
    benign_mask    = (y_true == 0)
    benign_as_inj  = int(((y_pred != 0) & benign_mask).sum())
    total_benign   = int(benign_mask.sum())
    fpr_benign     = benign_as_inj / total_benign if total_benign else 0.0

    metrics: dict[str, Any] = {
        "model":       model_name,
        "split":       split_name,
        "accuracy":    round(accuracy, 4),
        "macro_f1":    round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "fpr_benign":  round(fpr_benign, 4),   # false positive rate on benign queries
        "per_class": {
            cls: {
                "f1":        round(float(f1_per_class[i]),        4),
                "precision": round(float(precision_per_class[i]), 4),
                "recall":    round(float(recall_per_class[i]),    4),
            }
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix": cm.tolist(),
        "latency_ms_per_example": round(latency_ms, 4) if latency_ms else None,
    }

    # ── Console report ────────────────────────────────────────────────────────
    _print_report(metrics, cm)

    # ── Save ──────────────────────────────────────────────────────────────────
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        metrics_path = output_dir / f"{model_name}_{split_name}_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        cm_path = output_dir / f"{model_name}_{split_name}_confusion_matrix.csv"
        import pandas as pd
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(cm_path)

        logger.info("Metrics saved to %s", output_dir)

    return metrics


def _print_report(metrics: dict, cm: np.ndarray) -> None:
    m = metrics
    print(f"\n{'='*60}")
    print(f"  {m['model'].upper()}  —  {m['split'].upper()} SET")
    print(f"{'='*60}")
    print(f"  Accuracy    : {m['accuracy']:.4f}")
    print(f"  Macro F1    : {m['macro_f1']:.4f}   ← primary metric")
    print(f"  Weighted F1 : {m['weighted_f1']:.4f}")
    print(f"  FPR (benign): {m['fpr_benign']:.4f}   ← false positive rate on benign queries")
    if m["latency_ms_per_example"]:
        print(f"  Latency     : {m['latency_ms_per_example']:.2f} ms / example")
    print()
    print(f"  {'Class':12s}  {'F1':>6}  {'Precision':>10}  {'Recall':>8}")
    print(f"  {'-'*44}")
    for cls, vals in m["per_class"].items():
        print(
            f"  {cls:12s}  {vals['f1']:>6.4f}  "
            f"{vals['precision']:>10.4f}  {vals['recall']:>8.4f}"
        )
    print()
    print("  Confusion matrix (rows=true, cols=pred):")
    print(f"  {'':12s}  " + "  ".join(f"{c:>10}" for c in CLASSES))
    for i, cls in enumerate(CLASSES):
        row = "  ".join(f"{cm[i,j]:>10,}" for j in range(3))
        print(f"  {cls:12s}  {row}")
    print(f"{'='*60}\n")


def timed_predict(model, X: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Run model.predict(X) and return (predictions, latency_ms_per_example).
    Works for sklearn models (have .predict) and PyTorch models that expose
    a .predict() wrapper method.
    """
    start    = time.perf_counter()
    y_pred   = model.predict(X)
    elapsed  = (time.perf_counter() - start) * 1000   # ms
    per_ex   = elapsed / len(X)
    return np.asarray(y_pred), per_ex


def compare_models(results: list[dict]) -> None:
    """
    Print a side-by-side comparison table for your thesis results chapter.
    Pass a list of metrics dicts returned by evaluate().
    """
    print(f"\n{'='*70}")
    print("  MODEL COMPARISON — MACRO F1 (primary) + PER-CLASS F1")
    print(f"{'='*70}")
    header = f"  {'Model':18s}  {'MacroF1':>8}  {'FPR':>6}  {'Benign':>8}  {'Indirect':>9}  {'Direct':>8}"
    print(header)
    print(f"  {'-'*70}")
    for r in sorted(results, key=lambda x: -x["macro_f1"]):
        pc = r["per_class"]
        print(
            f"  {r['model']:18s}  {r['macro_f1']:>8.4f}  "
            f"{r.get('fpr_benign', 0):>6.4f}  "
            f"{pc['benign']['f1']:>8.4f}  "
            f"{pc['indirect']['f1']:>9.4f}  "
            f"{pc['direct']['f1']:>8.4f}"
        )
    print(f"{'='*70}\n")