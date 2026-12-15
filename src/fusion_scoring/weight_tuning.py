"""
Weight Tuning — learns optimal fusion weights from validation set signals.

Uses logistic regression on the signal matrix to find weights that
maximise macro-F1 on the validation set. The learned coefficients
become the fusion weights in pipeline.yaml.

WHY LOGISTIC REGRESSION FOR WEIGHT TUNING:
  Logistic regression trained on the signal matrix [P_lr, P_rf, P_bilstm,
  P_simcse, drift_flag, register_flag] with binary injection label finds
  the linear combination of signals that maximises classification accuracy.
  The learned coefficients directly correspond to fusion weights.

  This is principled because:
  1. The val set is held out from all model training — weights are tuned
     on genuinely unseen data relative to model training
  2. LR coefficients are interpretable — you can report which signals
     the tuning found most discriminative
  3. LR is fast — runs in seconds on CPU, no GPU needed

USAGE:
  python -m src.fusion_scoring.weight_tuning
  python -m src.fusion_scoring.weight_tuning --splits-dir data/processed/splits
                                              --models-dir data/processed/models
                                              --update-config
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def build_signal_matrix(
    signal_rows: list[dict],
    signal_keys: list[str],
) -> np.ndarray:
    """
    Convert list of signal dicts to numpy matrix (n_examples, n_signals).
    """
    return np.array([
        [row[k] for k in signal_keys]
        for row in signal_rows
    ], dtype=np.float32)


def tune_weights(
    val_signals:  list[dict],
    val_labels:   np.ndarray,
    signal_keys:  list[str] | None = None,
) -> dict[str, float]:
    """
    Learn optimal fusion weights from validation set signal matrix.

    Parameters
    ----------
    val_signals  : list of signal dicts, one per val example
                   each dict contains: p_lr, p_rf, p_bilstm, p_simcse,
                   drift_flag, register_flag
    val_labels   : binary labels (0=benign, 1=injection)
    signal_keys  : which signals to include (None = all six)

    Returns
    -------
    dict mapping signal name to learned weight (normalised to sum to 1)
    """
    if signal_keys is None:
        signal_keys = [
            "p_lr", "p_rf", "p_bilstm", "p_simcse",
            "drift_flag", "register_flag",
        ]

    X = build_signal_matrix(val_signals, signal_keys)
    y = val_labels

    # Scale features so LR coefficients are comparable
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
    )
    lr.fit(X_scaled, y)

    # Coefficients from the injection class
    # For binary LR: coef_[0] are the weights for class 1 (injection)
    coefs = lr.coef_[0]

    # Clip negative coefficients to zero — a signal should only increase
    # risk, not decrease it. Negative coefficients would mean the signal
    # is inversely correlated with injection, which shouldn't happen for
    # well-designed signals.
    coefs = np.clip(coefs, 0, None)

    # Normalise to sum to 1 so weights are interpretable as proportions
    total = coefs.sum()
    if total == 0:
        # Fallback to equal weights if all coefficients are zero
        logger.warning("All LR coefficients clipped to zero — using equal weights")
        weights = {k: 1.0/len(signal_keys) for k in signal_keys}
    else:
        weights = {k: float(round(c/total, 4)) for k, c in zip(signal_keys, coefs)}

    # Validation score with learned weights
    raw_scores = X @ np.array([weights[k] for k in signal_keys])
    y_pred     = (raw_scores > 0.5).astype(int)
    val_f1     = f1_score(y, y_pred, average="macro", zero_division=0)

    # Equal weight baseline for comparison
    equal_weights = {k: round(1.0/len(signal_keys), 4) for k in signal_keys}
    eq_scores     = X @ np.array([equal_weights[k] for k in signal_keys])
    eq_pred       = (eq_scores > 0.5).astype(int)
    eq_f1         = f1_score(y, eq_pred, average="macro", zero_division=0)

    print(f"\n=== Weight Tuning Results ===")
    print(f"Signal weights learned by logistic regression on val set:")
    for k, w in sorted(weights.items(), key=lambda x: -x[1]):
        bar = "█" * int(w * 40)
        print(f"  {k:20s}: {w:.4f}  {bar}")
    print(f"\nVal macro-F1 with learned weights : {val_f1:.4f}")
    print(f"Val macro-F1 with equal weights   : {eq_f1:.4f}")
    print(f"Improvement from tuning           : {val_f1 - eq_f1:+.4f}")

    return weights


def update_config(
    weights:     dict[str, float],
    config_path: str | Path = "configs/pipeline.yaml",
) -> None:
    """
    Update pipeline.yaml with learned weights.
    """
    import yaml
    config_path = Path(config_path)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if "fusion_scoring" not in cfg:
        cfg["fusion_scoring"] = {}
    cfg["fusion_scoring"]["weights"] = weights

    with open(config_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

    print(f"Updated: {config_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir",  default="data/processed/splits")
    parser.add_argument("--models-dir",  default="data/processed/models")
    parser.add_argument("--update-config", action="store_true")
    args = parser.parse_args()

    # Expects the val-set signal matrix to have been computed in batch mode
    # and saved as val_signals.json: {"signals": [ {signal: value}, ... ],
    # "labels": [0/1, ...]}.
    signals_path = Path(args.models_dir) / "val_signals.json"
    if not signals_path.exists():
        print(f"val_signals.json not found at {signals_path}")
        print("Compute the val-set signal matrix first (see the comment above).")
    else:
        data       = json.loads(signals_path.read_text())
        signals    = data["signals"]
        labels     = np.array(data["labels"])
        weights    = tune_weights(signals, labels)

        if args.update_config:
            update_config(weights)