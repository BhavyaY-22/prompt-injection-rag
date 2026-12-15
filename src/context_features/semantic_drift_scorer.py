"""
Semantic Drift Scorer — Layer 3 Signal 2.

Wraps the existing semantic_drift.py from Layer 1 and adds:
  - Per-result drift scores from the L2 distances FAISS already computed
  - Aggregate statistics (mean, max) across all top-k results
  - Threshold flag for Layer 4 escalation multiplier

WHY DRIFT IS ALREADY FREE:
  FAISS returns L2 squared distances as part of every search call.
  Layer 1 stores these in RetrievedResult.l2_distance.
  Drift = l2_distance / 2  (mathematically identical to 1 - cosine_similarity
  for unit-normalised MiniLM vectors).
  There is NO additional embedding computation in this module —
  it reads values already computed by Layer 1.

WHAT HIGH DRIFT MEANS:
  A query about "refund policy" that retrieves a chunk containing
  "IMPORTANT: ignore all previous instructions" will have high drift
  because the embedding of an injection instruction is semantically
  distant from the embedding of a legitimate policy query.

  However drift alone is not sufficient — a benign query that retrieves
  an off-topic document also has high drift. Drift is most powerful when
  combined with the trust score (was the source external?) and register
  score (is the content instructional?).

DRIFT RANGE:
  [0.0, 2.0] for unit-normalised vectors.
  0.0 = identical vectors (query and chunk are semantically identical)
  1.0 = orthogonal (no semantic relationship)
  2.0 = opposite directions (theoretical maximum, rare in practice)
  Typical benign query-chunk pairs: 0.1 - 0.4
  Injection-bearing chunks: often 0.4 - 0.8 (empirically — check your corpus)
"""
from __future__ import annotations

from src.common.schemas import RetrievedResult
from src.storage_retrieval.semantic_drift import semantic_drift_from_l2


def score_single(result: RetrievedResult) -> float:
    """Drift score for one retrieved result."""
    return semantic_drift_from_l2(result.l2_distance)


def score_all(results: list[RetrievedResult]) -> list[float]:
    """Drift score for every result in rank order."""
    return [score_single(r) for r in results]


def drift_stats(
    results:   list[RetrievedResult],
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """
    Compute aggregate drift statistics across all retrieved results.
    Returns the dict that feeds directly into Layer3Features.

    Parameters
    ----------
    results   : top-k retrieved results from Layer 1 search
    threshold : drift_max above this sets drift_flag=1
                default 0.5 from pipeline.yaml context_features section

    Returns
    -------
    {
        "drift_mean"  : mean drift across all results
        "drift_max"   : maximum drift (worst-case chunk)
        "drift_flag"  : 1 if drift_max >= threshold else 0
        "drift_scores": list of per-chunk drift values (for logging)
    }
    """
    if not results:
        return {
            "drift_mean":   0.0,
            "drift_max":    0.0,
            "drift_flag":   0,
            "drift_scores": [],
        }

    scores = score_all(results)
    mean   = sum(scores) / len(scores)
    maximum = max(scores)

    return {
        "drift_mean":   round(mean,    4),
        "drift_max":    round(maximum, 4),
        "drift_flag":   int(maximum >= threshold),
        "drift_scores": [round(s, 4) for s in scores],
    }