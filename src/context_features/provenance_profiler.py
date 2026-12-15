"""
Provenance Profiler — Layer 3 Signal 1.

Converts the TrustLevel enum (stamped at ingestion in Layer 1) into a
numeric trust score consumed by the Layer 4 fusion formula.

DESIGN RATIONALE:
  Trust is stamped ONCE at ingestion time based on source directory:
    verified_internal/  → VERIFIED_INTERNAL
    scraped_external/   → SCRAPED_EXTERNAL
    user_submitted/     → USER_SUBMITTED

  It is never re-inferred from content — this is intentional. An attacker
  who controls a scraped_external document cannot make it appear trusted
  by crafting its content carefully. Trust is a property of the source
  channel, not the content.

TRUST SCORE MAPPING:
  VERIFIED_INTERNAL → 1.0   (fully trusted — internal knowledge base)
  USER_SUBMITTED    → 0.5   (partially trusted — known contributor but
                              content is unverified)
  UNKNOWN           → 0.25  (no provenance information available)
  SCRAPED_EXTERNAL  → 0.0   (untrusted — arbitrary web content)

  Lower score = higher risk contribution to Layer 4 fusion.
  The escalation multiplier (M=1.4) in Layer 4 fires when trust_score < 0.5,
  meaning SCRAPED_EXTERNAL and UNKNOWN sources trigger escalation.

THESIS NOTE:
  This signal is entirely orthogonal to the content-based signals in
  Layer 2 and the other Layer 3 signals. A document can have perfectly
  benign-looking content and still receive trust_score=0.0 if it came
  from a scraped source. This orthogonality is what makes the fusion
  architecture robust — no single signal can be gamed in isolation.
"""
from __future__ import annotations

from src.common.schemas import TrustLevel, RetrievedResult


# Trust score mapping — defined once, used everywhere
TRUST_SCORE_MAP: dict[TrustLevel, float] = {
    TrustLevel.VERIFIED_INTERNAL: 1.0,
    TrustLevel.USER_SUBMITTED:    0.5,
    TrustLevel.UNKNOWN:           0.25,
    TrustLevel.SCRAPED_EXTERNAL:  0.0,
}


def trust_score(trust_level: TrustLevel) -> float:
    """
    Convert a TrustLevel enum value to a numeric trust score [0.0, 1.0].
    Lower score = higher risk. Returns 0.25 (UNKNOWN) for any unrecognised value.
    """
    return TRUST_SCORE_MAP.get(trust_level, 0.25)


def trust_score_from_results(results: list[RetrievedResult]) -> float:
    """
    Compute trust score from a list of retrieved results.
    Returns the MINIMUM trust score across all retrieved chunks —
    a single untrusted chunk in the top-k is enough to flag the retrieval
    as potentially compromised.

    Returns 1.0 (fully trusted) if the results list is empty.
    """
    if not results:
        return 1.0
    return min(trust_score(r.chunk.trust_level) for r in results)


def top_chunk_trust_score(results: list[RetrievedResult]) -> float:
    """
    Trust score of the single highest-ranked retrieved chunk (rank=0).
    Used when you want to score the primary retrieved source rather than
    the worst-case across all top-k.
    """
    if not results:
        return 1.0
    top = min(results, key=lambda r: r.rank)
    return trust_score(top.chunk.trust_level)


def is_untrusted(trust_level: TrustLevel) -> bool:
    """
    Returns True if the source should trigger the escalation multiplier
    in Layer 4. Threshold: trust_score < 0.5.
    """
    return trust_score(trust_level) < 0.5