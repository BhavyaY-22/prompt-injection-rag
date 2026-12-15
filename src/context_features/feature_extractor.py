"""
Feature Extractor — Layer 3 combiner.

Takes Layer 1 retrieval results and produces a Layer3Features object
by calling all three signals in sequence:
  1. Provenance profiler  → trust_score
  2. Semantic drift scorer → drift_mean, drift_max, drift_flag
  3. Register classifier  → register_score, register_flag

This is the single entry point Layer 4 calls — it never imports the
individual signal modules directly.

SIGNAL INDEPENDENCE:
  The three signals are intentionally kept independent (not fused here).
  Layer 4 performs the fusion with learnable weights. Keeping signals
  separate enables clean ablation studies: you can disable any one
  signal in Layer 4 and measure its individual contribution.

REGISTER CLASSIFIER LOADING:
  The RegisterClassifier is loaded once and reused across all queries.
  Pass a pre-loaded instance to extract() to avoid reloading the model
  on every call — DistilBERT loading takes ~2-3 seconds.
"""
from __future__ import annotations

import logging
from typing import Optional

from src.common.config import Layer3Config
from src.common.schemas import Layer3Features, RetrievedResult
from src.context_features.provenance_profiler import (
    trust_score_from_results, top_chunk_trust_score,
)
from src.context_features.semantic_drift_scorer import drift_stats
from src.context_features.register_classifier import RegisterClassifier

logger = logging.getLogger(__name__)


def extract(
    results:              list[RetrievedResult],
    config:               Layer3Config,
    register_classifier:  Optional[RegisterClassifier] = None,
) -> Layer3Features:
    """
    Extract all three Layer 3 signals from a list of retrieved results.

    Parameters
    ----------
    results              : top-k results from Layer 1 FAISS search
    config               : Layer3Config with drift/register thresholds
    register_classifier  : pre-loaded RegisterClassifier instance.
                           If None, register_score=0.0 and register_flag=0
                           (useful for testing provenance + drift in isolation
                           before the register classifier is trained).

    Returns
    -------
    Layer3Features with all signals populated.
    """
    if not results:
        logger.warning("extract() called with empty results list — returning zero features.")
        return Layer3Features(
            trust_score=1.0,
            drift_mean=0.0,
            drift_max=0.0,
            drift_flag=0,
            register_score=0.0,
            register_flag=0,
        )

    # ── Signal 1: Provenance trust ────────────────────────────────────────
    t_score = trust_score_from_results(results)

    # ── Signal 2: Semantic drift ──────────────────────────────────────────
    d_stats = drift_stats(results, threshold=config.drift_threshold)

    # ── Signal 3: Register classification ─────────────────────────────────
    # Score only the top-ranked chunk — it's the primary influence on the
    # LLM response. Scoring all chunks would add latency without much benefit
    # since lower-ranked chunks contribute less to the final response.
    top_result = min(results, key=lambda r: r.rank)
    top_text   = top_result.chunk.text

    if register_classifier is not None:
        r_score = register_classifier.instructional_score(top_text)
        r_flag  = int(r_score >= config.register_threshold)
    else:
        r_score = 0.0
        r_flag  = 0
        logger.debug("Register classifier not provided — register signal set to 0.")

    return Layer3Features(
        trust_score=t_score,
        drift_mean=d_stats["drift_mean"],
        drift_max=d_stats["drift_max"],
        drift_flag=d_stats["drift_flag"],
        register_score=round(r_score, 4),
        register_flag=r_flag,
        source_type=top_result.chunk.source_type.value,
        top_chunk_text=top_text[:200],
    )


def load_register_classifier(
    config: Layer3Config,
    device: str = "cpu",
) -> RegisterClassifier:
    """
    Convenience loader — call once at pipeline startup, pass the result
    to every extract() call rather than reloading per query.
    """
    return RegisterClassifier.load(config.register_model_dir, device_str=device)