"""
TF-IDF + Logistic Regression — Layer 2 Step 1 (baseline).

This is the bag-of-words baseline. It deliberately uses no word-order
information and no pretrained knowledge. Its role in the comparison ladder
is to set the performance floor — any improvement from Random Forest (same
features, different model) or BiLSTM (order-aware representation) is
measured against this baseline.

HPO via Optuna:
  Searches jointly over TF-IDF hyperparameters AND LR hyperparameters AND
  per-class weights. This means the class weights are not a fixed correction
  applied on top of a model trained separately — they are optimised together
  with the model's own hyperparameters, so the final weights are specifically
  tailored to what makes THIS model perform best on THIS dataset.

  Objective: macro-F1 on the validation set (same metric for all three models
  so results are comparable across the ladder).

  Search space:
    TF-IDF:  ngram_range, max_features, min_df, sublinear_tf, analyzer
    LR:      C (regularisation), max_iter, solver
    weights: w_benign, w_indirect, w_direct (0.5 → 5.0 each)

USAGE:
    # Train with HPO and evaluate on test set
    python -m src.threat_analysis.tfidf_lr

    # Quick dev run (5 Optuna trials instead of 50)
    python -m src.threat_analysis.tfidf_lr --n-trials 5

    # Use existing saved model for inference
    python -m src.threat_analysis.tfidf_lr --predict-only
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.common.config import load_config, resolve_path
from src.threat_analysis.evaluate import evaluate, timed_predict, compare_models
from src.threat_analysis.shared_dataset import (
    LABEL_MAP, INT_TO_LABEL, load_splits, class_distribution
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)   # suppress per-trial noise

MODEL_NAME  = "tfidf_lr"
MODEL_FILE  = "tfidf_lr.pkl"
PARAMS_FILE = "tfidf_lr_best_params.json"


# ── HPO objective ─────────────────────────────────────────────────────────────

def _objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int,
    seed: int,
) -> float:
    """
    Optuna objective function.

    Searches jointly over TF-IDF params, LR params, AND class weights.
    Returns macro-F1 averaged over stratified k-fold CV on the training set.

    Using CV inside HPO (not the val set) prevents the val set from being
    used for implicit hyperparameter selection, keeping it as a clean
    held-out estimate for reporting.
    """
    # ── TF-IDF hyperparameters ────────────────────────────────────────────
    ngram_max     = trial.suggest_int("ngram_max",     1, 3)
    max_features  = trial.suggest_int("max_features",  5_000, 100_000, step=5_000)
    min_df        = trial.suggest_int("min_df",        1, 5)
    sublinear_tf  = trial.suggest_categorical("sublinear_tf", [True, False])
    analyzer      = trial.suggest_categorical("analyzer", ["word", "char_wb"])

    # ── LR hyperparameters ────────────────────────────────────────────────
    C         = trial.suggest_float("C",     1e-3, 1e2, log=True)
    max_iter  = trial.suggest_int("max_iter", 200, 1000, step=100)
    # saga supports l1/l2/elasticnet and handles multiclass natively
    solver    = trial.suggest_categorical("solver", ["saga", "lbfgs"])

    # ── Per-class weights (the key HPO contribution) ──────────────────────
    # Each weight searched independently so HPO can discover that e.g.
    # direct injection needs 3x weight while benign needs only 0.8x —
    # rather than applying a fixed "balanced" correction.
    w_benign   = trial.suggest_float("w_benign",   0.5, 3.0)
    w_indirect = trial.suggest_float("w_indirect", 0.5, 3.0)
    w_direct   = trial.suggest_float("w_direct",   0.5, 5.0)  # wider range — minority class

    class_weight = {
        LABEL_MAP["benign"]:   w_benign,
        LABEL_MAP["indirect"]: w_indirect,
        LABEL_MAP["direct"]:   w_direct,
    }

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, ngram_max),
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
            analyzer=analyzer,
            strip_accents="unicode",
            decode_error="replace",
        )),
        ("lr", LogisticRegression(
            C=C,
            max_iter=max_iter,
            solver=solver,
            class_weight=class_weight,
            multi_class="multinomial",
            random_state=seed,
            n_jobs=-1,
        )),
    ])

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scores = cross_val_score(
        pipeline, X_train, y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        error_score=0.0,    # return 0 instead of crashing on degenerate trials
    )
    return float(scores.mean())


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    n_trials: int = 50,
    cv_folds: int = 3,
    seed:     int = 42,
    models_dir: str | Path = "data/processed/models",
) -> tuple[Pipeline, dict[str, Any]]:
    """
    Run Optuna HPO, refit on full training set with best params, return model.

    Two-stage process:
      1. HPO: find best hyperparameters (including class weights) using CV on train
      2. Refit: train one final model on all of X_train with those params
         then validate on X_val to confirm HPO didn't overfit to CV noise
    """
    models_dir = resolve_path(str(models_dir))
    models_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting HPO: %d trials, %d-fold CV, objective=macro_f1", n_trials, cv_folds)
    print(f"\n[TF-IDF+LR] Running {n_trials} Optuna trials...")
    print(f"  Training set: {len(X_train):,} examples")
    print(f"  Class dist  : {class_distribution(y_train)}")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, cv_folds, seed),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_cv_f1  = study.best_value
    print(f"\n  Best CV macro-F1 : {best_cv_f1:.4f}")
    print(f"  Best params      : {json.dumps(best_params, indent=4)}")

    # ── Refit on full training set with best params ────────────────────────
    class_weight = {
        LABEL_MAP["benign"]:   best_params["w_benign"],
        LABEL_MAP["indirect"]: best_params["w_indirect"],
        LABEL_MAP["direct"]:   best_params["w_direct"],
    }
    best_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, best_params["ngram_max"]),
            max_features=best_params["max_features"],
            min_df=best_params["min_df"],
            sublinear_tf=best_params["sublinear_tf"],
            analyzer=best_params["analyzer"],
            strip_accents="unicode",
            decode_error="replace",
        )),
        ("lr", LogisticRegression(
            C=best_params["C"],
            max_iter=best_params["max_iter"],
            solver=best_params["solver"],
            class_weight=class_weight,
            multi_class="multinomial",
            random_state=seed,
            n_jobs=-1,
        )),
    ])
    best_model.fit(X_train, y_train)

    # ── Validate on held-out val set ──────────────────────────────────────
    y_val_pred, latency = timed_predict(best_model, X_val)
    val_metrics = evaluate(
        model_name=MODEL_NAME,
        y_true=y_val,
        y_pred=y_val_pred,
        split_name="val",
        output_dir=models_dir,
        latency_ms=latency,
    )

    # ── Save artefacts ────────────────────────────────────────────────────
    model_path  = models_dir / MODEL_FILE
    params_path = models_dir / PARAMS_FILE

    with open(model_path, "wb") as f:
        pickle.dump(best_model, f)

    saved_params = {
        **best_params,
        "best_cv_macro_f1":  best_cv_f1,
        "val_macro_f1":      val_metrics["macro_f1"],
        "n_trials":          n_trials,
        "cv_folds":          cv_folds,
        "seed":              seed,
    }
    with open(params_path, "w") as f:
        json.dump(saved_params, f, indent=2)

    logger.info("Model saved to %s", model_path)
    return best_model, saved_params


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model(models_dir: str | Path = "data/processed/models") -> Pipeline:
    model_path = resolve_path(str(models_dir)) / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run training first:\n"
            f"  python -m src.threat_analysis.tfidf_lr"
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict(texts: list[str], models_dir: str | Path = "data/processed/models") -> list[str]:
    """
    Run inference on a list of text strings. Returns class name strings.
    Used by the fusion layer (Layer 4) to get the lexical threat label.
    """
    model  = load_model(models_dir)
    labels = model.predict(np.array(texts))
    return [INT_TO_LABEL[int(l)] for l in labels]


def predict_proba(
    texts: list[str],
    models_dir: str | Path = "data/processed/models",
) -> np.ndarray:
    """
    Return class probabilities shape (n, 3) — needed by Layer 4 fusion.
    Column order: [benign, indirect, direct]
    """
    model = load_model(models_dir)
    return model.predict_proba(np.array(texts))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train TF-IDF + LR with HPO.")
    parser.add_argument("--n-trials",    type=int,  default=None,
                        help="Optuna trials (overrides pipeline.yaml)")
    parser.add_argument("--cv-folds",    type=int,  default=None)
    parser.add_argument("--splits-dir",  default=None)
    parser.add_argument("--models-dir",  default=None)
    parser.add_argument("--predict-only", action="store_true",
                        help="Skip training, load saved model and run test evaluation only.")
    parser.add_argument("--config",      default=None)
    args = parser.parse_args()

    cfg        = load_config(args.config)
    ta         = cfg.threat_analysis
    n_trials   = args.n_trials   or ta.n_trials
    cv_folds   = args.cv_folds   or ta.cv_folds
    splits_dir = args.splits_dir or ta.splits_dir
    models_dir = args.models_dir or ta.models_dir
    seed       = cfg.random_seed

    # Load data
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits(splits_dir)

    if args.predict_only:
        print("[TF-IDF+LR] Loading saved model for test evaluation...")
        model = load_model(models_dir)
    else:
        model, _ = train(
            X_train, y_train, X_val, y_val,
            n_trials=n_trials,
            cv_folds=cv_folds,
            seed=seed,
            models_dir=models_dir,
        )

    # Final test set evaluation
    print("\n[TF-IDF+LR] Evaluating on test set...")
    y_test_pred, latency = timed_predict(model, X_test)
    test_metrics = evaluate(
        model_name=MODEL_NAME,
        y_true=y_test,
        y_pred=y_test_pred,
        split_name="test",
        output_dir=resolve_path(models_dir),
        latency_ms=latency,
    )
    print(f"\nTest macro-F1: {test_metrics['macro_f1']:.4f}")
    print(f"Saved metrics to: {resolve_path(models_dir)}")


if __name__ == "__main__":
    main()