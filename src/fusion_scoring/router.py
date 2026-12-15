"""
Router — maps risk score to action and provides audit logging.

Separates the routing logic from the scoring logic so thresholds
can be adjusted without touching the fusion formula.

Three tiers:
  LOW    (score < 0.3) → pass      : query processed normally
  MEDIUM (0.3 ≤ score < 0.6) → warn : query processed with warning logged
  HIGH   (score ≥ 0.6) → block     : query rejected, incident logged

Thresholds are configurable in pipeline.yaml fusion_scoring section.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from src.common.schemas import FusionResult

logger = logging.getLogger(__name__)


def route(result: FusionResult) -> str:
    """
    Return the action string from a FusionResult.
    Logs the decision for audit purposes.
    """
    logger.info(
        "ROUTING | action=%s | %s",
        result.action, result.explanation,
    )
    return result.action


def log_incident(
    result:     FusionResult,
    query:      str,
    output_dir: str | Path | None = None,
) -> None:
    """
    Log a medium or high risk incident for audit review.
    Only fires for warn/block actions — pass actions are not logged.
    """
    if result.action == "pass":
        return

    incident = {
        "timestamp":  datetime.utcnow().isoformat(),
        "action":     result.action,
        "risk_score": result.risk_score,
        "risk_tier":  result.risk_tier,
        "query":      query[:200],
        "signals":    result.signals,
        "explanation":result.explanation,
    }

    logger.warning("INCIDENT | %s", json.dumps(incident))

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        log_file = output_dir / "incidents.jsonl"
        with open(log_file, "a") as f:
            f.write(json.dumps(incident) + "\n")


def summarise_actions(results: list[FusionResult]) -> dict:
    """
    Count actions across a list of results.
    Used in evaluation to report tier distribution.
    """
    counts = {"pass": 0, "warn": 0, "block": 0}
    for r in results:
        counts[r.action] = counts.get(r.action, 0) + 1
    total = len(results)
    return {
        "counts": counts,
        "rates": {k: round(v/total, 4) for k, v in counts.items()},
        "total": total,
    }