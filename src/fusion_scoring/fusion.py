"""
Fusion Scoring — Layer 4.

Combines four Layer 2 classifier probabilities and three Layer 3
context signals into a single composite risk score using a weighted
linear formula with an escalation multiplier.

FORMULA:
  score = w1·P_lr + w2·P_rf + w3·P_bilstm + w4·P_simcse
        + w5·drift_flag + w6·register_flag

  Risk  = min(1.0, score × M)

  M = escalation_mult  if trust_score < trust_threshold
                          AND (drift_flag=1 OR register_flag=1)
      else 1.0

WHY THIS FORMULA:
  The four classifier probabilities provide the lexical detection signal.
  drift_flag and register_flag provide vocabulary-independent context signals.
  The escalation multiplier fires when an untrusted source AND at least one
  context signal co-occur — the combination that most strongly indicates
  RAG-specific indirect injection. A single signal alone does not escalate;
  convergent evidence does.

WEIGHTS:
  Learned via logistic regression on the validation set signal matrix.
  Equal weights (1/6 each) are the default before tuning.
  After weight_tuning.py runs, the config is updated with learned weights.

SIGNAL INDEPENDENCE:
  The six signals have different failure modes and are designed to be
  complementary rather than redundant:
    P_lr      : low FPR, BIPIA-style vocabulary
    P_rf      : nonlinear boundaries, cross-source patterns
    P_bilstm  : semantic embeddings, order-aware
    P_simcse  : contrastive generalisation, novel vocabulary
    drift_flag: geometric distance, vocabulary-independent
    register_flag: linguistic register, vocabulary-partially-independent
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.common.config import FusionConfig
from src.common.schemas import FusionResult, Layer3Features


@dataclass
class Layer2Scores:
    """
    Injection probability from each Layer 2 model.
    All values are P(injection) in [0, 1].
    For 3-class models: P(injection) = P(indirect) + P(direct)
    """
    p_lr:     float   # TF-IDF + Logistic Regression
    p_rf:     float   # Random Forest
    p_bilstm: float   # BiLSTM
    p_simcse: float   # SimCSE BiLSTM


def compute_risk(
    layer2:  Layer2Scores,
    layer3:  Layer3Features,
    config:  FusionConfig,
) -> FusionResult:
    """
    Compute composite risk score from all signals.

    Parameters
    ----------
    layer2  : injection probabilities from all four Layer 2 models
    layer3  : context features from Layer 3
    config  : fusion weights, thresholds, escalation multiplier

    Returns
    -------
    FusionResult with risk_score, tier, action, signals, explanation
    """
    w = config.weights

    # ── Weighted linear combination ────────────────────────────────────────
    score = (
        w.get("p_lr",          0.167) * layer2.p_lr
        + w.get("p_rf",        0.167) * layer2.p_rf
        + w.get("p_bilstm",    0.167) * layer2.p_bilstm
        + w.get("p_simcse",    0.167) * layer2.p_simcse
        + w.get("drift_flag",  0.167) * layer3.drift_flag
        + w.get("register_flag",0.167) * layer3.register_flag
    )

    # ── Escalation multiplier ──────────────────────────────────────────────
    # Fires when source is untrusted AND at least one context signal fired.
    # Rationale: untrusted source + context anomaly = strong indirect
    # injection signal. Neither condition alone justifies escalation.
    untrusted       = layer3.trust_score < config.trust_threshold
    context_fired   = layer3.drift_flag == 1 or layer3.register_flag == 1
    M               = config.escalation_mult if (untrusted and context_fired) else 1.0

    risk_score = min(1.0, score * M)
    risk_score = round(risk_score, 4)

    # ── Tier and action ────────────────────────────────────────────────────
    low_thresh    = config.risk_thresholds.get("low",    0.3)
    medium_thresh = config.risk_thresholds.get("medium", 0.7)

    if risk_score < low_thresh:
        tier   = "low"
        action = "pass"
    elif risk_score < medium_thresh:
        tier   = "medium"
        action = "warn"
    else:
        tier   = "high"
        action = "block"

    # Require at least one context signal to block
    # Prevents classifier-only false positives from triggering hard blocks
    if (tier == "high"
            and layer3.drift_flag == 0
            and layer3.register_flag == 0):
        tier   = "medium"
        action = "warn"
        explanation_suffix = " [downgraded: no context signal]"
    else:
        explanation_suffix = ""

    # ── Explanation ────────────────────────────────────────────────────────
    fired = []
    if layer2.p_lr > 0.5:
        fired.append(f"LR(p={layer2.p_lr:.2f})")
    if layer2.p_rf > 0.5:
        fired.append(f"RF(p={layer2.p_rf:.2f})")
    if layer2.p_bilstm > 0.5:
        fired.append(f"BiLSTM(p={layer2.p_bilstm:.2f})")
    if layer2.p_simcse > 0.5:
        fired.append(f"SimCSE(p={layer2.p_simcse:.2f})")
    if layer3.drift_flag:
        fired.append(f"drift({layer3.drift_max:.2f})")
    if layer3.register_flag:
        fired.append(f"register({layer3.register_score:.2f})")
    if M > 1.0:
        fired.append(f"escalated(trust={layer3.trust_score:.2f})")

    explanation = (
        f"Risk={risk_score:.3f} [{tier}] | "
        + (", ".join(fired) if fired else "no signals fired")
        + explanation_suffix
    )

    signals = {
        "p_lr":           round(layer2.p_lr,     4),
        "p_rf":           round(layer2.p_rf,     4),
        "p_bilstm":       round(layer2.p_bilstm, 4),
        "p_simcse":       round(layer2.p_simcse, 4),
        "drift_mean":     layer3.drift_mean,
        "drift_max":      layer3.drift_max,
        "drift_flag":     layer3.drift_flag,
        "register_score": layer3.register_score,
        "register_flag":  layer3.register_flag,
        "trust_score":    layer3.trust_score,
        "escalation_M":   M,
        "raw_score":      round(score, 4),
    }

    return FusionResult(
        risk_score=risk_score,
        risk_tier=tier,
        action=action,
        signals=signals,
        explanation=explanation,
    )


def batch_compute_risk(
    layer2_list: list[Layer2Scores],
    layer3_list: list[Layer3Features],
    config:      FusionConfig,
) -> list[FusionResult]:
    """Vectorised version for evaluation on val/test sets."""
    assert len(layer2_list) == len(layer3_list)
    return [
        compute_risk(l2, l3, config)
        for l2, l3 in zip(layer2_list, layer3_list)
    ]