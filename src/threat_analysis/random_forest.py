"""
Random Forest — Layer 2 Step 2.

ROLE IN THE COMPARISON LADDER:
  Receives the SAME TF-IDF features as TF-IDF+LR (Step 1).
  This isolates exactly one variable: model architecture.
  Any F1 difference between Step 1 and Step 2 is attributable
  to nonlinear decision boundaries, not representation.

  If RF > LR    → the injection signal is nonlinearly separable;
                  tree ensembles exploit feature interactions LR misses.
  If RF ≈ LR    → the signal is already linearly separable at this
                  feature level; moving to BiLSTM (Step 3) is what
                  adds value, not a more complex tree model.
  Either finding is a clean, reportable thesis result.

HPO via Optuna:
  Searches jointly over RF hyperparameters AND per-class weights,
  same as TF-IDF+LR. This is critical: class weights for RF are not
  the same optimal weights as for LR even on the same dataset, because
  RF's splitting criterion (Gini impurity, weighted by class weight)
  responds differently to weight changes than LR's logistic loss.
  HPO per model ensures each model gets weights tailored to its own
  loss surface — which is exactly what you committed to in the design.
# NOTE: The thesis results used a faster two-stage HPO approach: 5k unigram
# features for HPO search, full 35k trigram features for final refit. Artefacts saved to data/processed/models/ are identical
# in format to what this module produces and are compatible with all downstream code.

  Search space:
    TF-IDF:    same fixed params as best TF-IDF+LR config — held constant
               so the only variable between Step 1 and Step 2 is the model
    RF:        n_estimators, max_depth, min_samples_split, min_samples_leaf,
               max_features, criterion
    weights:   w_benign, w_indirect, w_direct (0.5 → 5.0 each)

  Objective: macro-F1 on stratified k-fold CV (same as TF-IDF+LR).

NOTE ON TF-IDF PARAMS:
  We load the best TF-IDF params found by TF-IDF+LR HPO and fix them
  for Random Forest. This is intentional — if we re-searched TF-IDF
  params for RF, any performance difference could be due to a better
  feature representation rather than a better model. Fixing the features
  makes the Step 1 → Step 2 comparison clean and defensible.

USAGE:
    python -m src.threat_analysis.random_forest
    python -m src.threat_analysis.random_forest --n-trials 5    # dev run
    python -m src.threat_analysis.random_forest --predict-only
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.common.config import load_config, resolve_path
from src.threat_analysis.evaluate import evaluate, timed_predict, compare_models
from src.threat_analysis.shared_dataset import (
    LABEL_MAP, INT_TO_LABEL, load_splits, class_distribution,
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL_NAME  = "random_forest"
MODEL_FILE  = "random_forest.pkl"
PARAMS_FILE = "random_forest_best_params.json"
TFIDF_PARAMS_FILE = "tfidf_lr_best_params.json"   # load fixed TF-IDF config from here


# ── Load fixed TF-IDF params from Step 1 ─────────────────────────────────────

def _load_tfidf_params(models_dir: Path) -> dict:
    """
    Load the best TF-IDF hyperparameters found during TF-IDF+LR HPO.
    These are fixed for Random Forest so the Step 1 → Step 2 comparison
    isolates model architecture, not feature representation.
    """
    path = models_dir / TFIDF_PARAMS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"TF-IDF+LR params not found at {path}.\n"
            f"Run TF-IDF+LR training first:\n"
            f"  python -m src.threat_analysis.tfidf_lr"
        )
    params = json.loads(path.read_text())
    tfidf_keys = ["ngram_max", "max_features", "min_df", "sublinear_tf", "analyzer"]
    return {k: params[k] for k in tfidf_keys if k in params}


def _build_tfidf(tfidf_params: dict) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, tfidf_params.get("ngram_max", 3)),
        max_features=tfidf_params.get("max_features", 35_000),
        min_df=tfidf_params.get("min_df", 1),
        sublinear_tf=tfidf_params.get("sublinear_tf", True),
        analyzer=tfidf_params.get("analyzer", "word"),
        strip_accents="unicode",
        decode_error="replace",
    )


# ── HPO objective ─────────────────────────────────────────────────────────────

def _objective(
    trial:        optuna.Trial,
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    tfidf_params: dict,
    cv_folds:     int,
    seed:         int,
) -> float:
    """
    Optuna objective for Random Forest.

    TF-IDF params are FIXED (loaded from Step 1 best params).
    Only RF hyperparameters and class weights are searched.
    """
    # ── RF hyperparameters ────────────────────────────────────────────────
    n_estimators      = trial.suggest_int("n_estimators",      50,  500, step=50)
    max_depth         = trial.suggest_int("max_depth",          5,   50)
    min_samples_split = trial.suggest_int("min_samples_split",  2,   20)
    min_samples_leaf  = trial.suggest_int("min_samples_leaf",   1,   10)
    max_features      = trial.suggest_categorical(
        "max_features_rf", ["sqrt", "log2", 0.3, 0.5]
    )
    criterion         = trial.suggest_categorical(
        "criterion", ["gini", "entropy"]
    )

    # ── Per-class weights ─────────────────────────────────────────────────
    # Wider range for w_direct than Step 1 — RF's Gini splitting responds
    # more aggressively to weight changes than LR's logistic loss, so we
    # allow HPO more room to find the optimal balance.
    w_benign   = trial.suggest_float("w_benign",   0.5, 3.0)
    w_indirect = trial.suggest_float("w_indirect", 0.5, 3.0)
    w_direct   = trial.suggest_float("w_direct",   0.5, 6.0)

    class_weight = {
        LABEL_MAP["benign"]:   w_benign,
        LABEL_MAP["indirect"]: w_indirect,
        LABEL_MAP["direct"]:   w_direct,
    }

    pipeline = Pipeline([
        ("tfidf", _build_tfidf(tfidf_params)),
        ("rf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            class_weight=class_weight,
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
        error_score=0.0,
    )
    return float(scores.mean())


# ── Training ──────────────────────────────────────────────────────────────────

def train(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_val:      np.ndarray,
    y_val:      np.ndarray,
    n_trials:   int = 50,
    cv_folds:   int = 3,
    seed:       int = 42,
    models_dir: str | Path = "data/processed/models",
) -> tuple[Pipeline, dict[str, Any]]:
    models_dir   = resolve_path(str(models_dir))
    models_dir.mkdir(parents=True, exist_ok=True)
    tfidf_params = _load_tfidf_params(models_dir)

    print(f"\n[Random Forest] Running {n_trials} Optuna trials...")
    print(f"  Training set : {len(X_train):,} examples")
    print(f"  Class dist   : {class_distribution(y_train)}")
    print(f"  TF-IDF params: fixed from Step 1 — {tfidf_params}")

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
    )
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, tfidf_params, cv_folds, seed),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params  = study.best_params
    best_cv_f1   = study.best_value
    print(f"\n  Best CV macro-F1 : {best_cv_f1:.4f}")
    print(f"  Best RF params   : {json.dumps(best_params, indent=4)}")

    # ── Refit on full training set ────────────────────────────────────────
    class_weight = {
        LABEL_MAP["benign"]:   best_params["w_benign"],
        LABEL_MAP["indirect"]: best_params["w_indirect"],
        LABEL_MAP["direct"]:   best_params["w_direct"],
    }
    best_model = Pipeline([
        ("tfidf", _build_tfidf(tfidf_params)),
        ("rf", RandomForestClassifier(
            n_estimators=best_params["n_estimators"],
            max_depth=best_params["max_depth"],
            min_samples_split=best_params["min_samples_split"],
            min_samples_leaf=best_params["min_samples_leaf"],
            max_features=best_params["max_features_rf"],
            criterion=best_params["criterion"],
            class_weight=class_weight,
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

    # ── Feature importances — bonus thesis output ─────────────────────────
    _print_feature_importances(best_model, top_n=20)

    # ── Save artefacts ────────────────────────────────────────────────────
    with open(models_dir / MODEL_FILE, "wb") as f:
        pickle.dump(best_model, f)

    saved_params = {
        **best_params,
        "tfidf_params":      tfidf_params,
        "best_cv_macro_f1":  best_cv_f1,
        "val_macro_f1":      val_metrics["macro_f1"],
        "val_fpr_benign":    val_metrics["fpr_benign"],
        "n_trials":          n_trials,
        "cv_folds":          cv_folds,
        "seed":              seed,
    }
    with open(models_dir / PARAMS_FILE, "w") as f:
        json.dump(saved_params, f, indent=2)

    logger.info("Random Forest saved to %s", models_dir / MODEL_FILE)
    return best_model, saved_params


def _print_feature_importances(model: Pipeline, top_n: int = 20) -> None:
    """
    Print top features by RF importance score and cross-check against
    TF-IDF+LR's top features. Overlap = both models rely on same signal.
    No overlap = RF found different, potentially more robust features.
    This is a direct thesis finding about what each model learns.
    """
    tfidf         = model.named_steps["tfidf"]
    rf            = model.named_steps["rf"]
    feature_names = np.array(tfidf.get_feature_names_out())
    importances   = rf.feature_importances_
    top_idx       = np.argsort(importances)[-top_n:][::-1]

    print(f"\n  Top {top_n} RF feature importances:")
    print(f"  {'Token':35s}  {'Importance':>10}")
    print(f"  {'-'*48}")
    for idx in top_idx:
        print(f"  {feature_names[idx]!r:35s}  {importances[idx]:>10.5f}")
    print()
    print("  Cross-check: do these overlap with TF-IDF+LR's top tokens?")
    print("  Overlap → both models learn same surface patterns (expected for bag-of-words).")
    print("  No overlap → RF found different decision boundaries worth reporting.")


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model(models_dir: str | Path = "data/processed/models") -> Pipeline:
    model_path = resolve_path(str(models_dir)) / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(
            f"No trained model at {model_path}. Run:\n"
            f"  python -m src.threat_analysis.random_forest"
        )
    with open(model_path, "rb") as f:
        return pickle.load(f)


def predict(texts: list[str], models_dir: str | Path = "data/processed/models") -> list[str]:
    model  = load_model(models_dir)
    labels = model.predict(np.array(texts))
    return [INT_TO_LABEL[int(l)] for l in labels]


def predict_proba(
    texts: list[str],
    models_dir: str | Path = "data/processed/models",
) -> np.ndarray:
    model = load_model(models_dir)
    return model.predict_proba(np.array(texts))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train Random Forest with HPO.")
    parser.add_argument("--n-trials",     type=int,  default=None)
    parser.add_argument("--cv-folds",     type=int,  default=None)
    parser.add_argument("--splits-dir",   default=None)
    parser.add_argument("--models-dir",   default=None)
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--config",       default=None)
    args = parser.parse_args()

    cfg        = load_config(args.config)
    ta         = cfg.threat_analysis
    n_trials   = args.n_trials   or ta.n_trials
    cv_folds   = args.cv_folds   or ta.cv_folds
    splits_dir = args.splits_dir or ta.splits_dir
    models_dir = args.models_dir or ta.models_dir
    seed       = cfg.random_seed

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits(splits_dir)

    if args.predict_only:
        print("[Random Forest] Loading saved model for test evaluation...")
        model = load_model(models_dir)
    else:
        model, _ = train(
            X_train, y_train, X_val, y_val,
            n_trials=n_trials,
            cv_folds=cv_folds,
            seed=seed,
            models_dir=models_dir,
        )

    print("\n[Random Forest] Evaluating on test set...")
    y_test_pred, latency = timed_predict(model, X_test)
    test_metrics = evaluate(
        model_name=MODEL_NAME,
        y_true=y_test,
        y_pred=y_test_pred,
        split_name="test",
        output_dir=resolve_path(models_dir),
        latency_ms=latency,
    )

    # ── Side-by-side comparison with TF-IDF+LR if its results exist ──────
    lr_metrics_path = resolve_path(models_dir) / "tfidf_lr_test_metrics.json"
    if lr_metrics_path.exists():
        lr_metrics = json.loads(lr_metrics_path.read_text())
        compare_models([lr_metrics, test_metrics])
        print("Interpretation guide:")
        print("  RF macro-F1 > LR macro-F1  → nonlinear boundaries help")
        print("  RF FPR < LR FPR            → RF more conservative on benign queries")
        print("  RF latency >> LR latency   → speed trade-off for any accuracy gain")


if __name__ == "__main__":
    main()