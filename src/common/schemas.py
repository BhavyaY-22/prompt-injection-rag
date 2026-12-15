"""
Shared data schemas — contracts passed between all four layers.
Define once here; every layer imports from here rather than redefining.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class SourceType(str, Enum):
    QUERY    = "query"
    DOCUMENT = "document"


class TrustLevel(str, Enum):
    """
    Three-tier provenance model. Set once at ingestion, never re-inferred.
    Determines whether the 1.4x escalation multiplier fires in Layer 4.
    """
    VERIFIED_INTERNAL = "verified_internal"
    SCRAPED_EXTERNAL  = "scraped_external"
    USER_SUBMITTED    = "user_submitted"
    UNKNOWN           = "unknown"


@dataclass
class DocumentChunk:
    """One retrievable unit of text after ingestion and chunking."""
    chunk_id:    str
    text:        str
    source_type: SourceType  = SourceType.DOCUMENT
    trust_level: TrustLevel  = TrustLevel.UNKNOWN
    source_path: Optional[str]        = None
    embedding:   Optional[np.ndarray] = None   # shape (384,), unit-normalised

    def __post_init__(self) -> None:
        if not self.text or not self.text.strip():
            raise ValueError(f"DocumentChunk {self.chunk_id!r} has empty text.")


@dataclass
class RetrievedResult:
    """One retrieved chunk plus its L2 distance and rank for a single query."""
    chunk:       DocumentChunk
    l2_distance: float
    rank:        int     # 0-indexed; 0 = closest


@dataclass
class QueryRecord:
    """
    A single incoming query plus everything computed for it across all layers.
    Layers 2–4 attach their scores to `extra` rather than modifying the schema.
    """
    query_id:  str
    raw_text:  str
    embedding: Optional[np.ndarray]      = None
    retrieved: list[RetrievedResult]     = field(default_factory=list)
    extra:     dict                      = field(default_factory=dict)

@dataclass
class Layer3Features:
    """
    Context-aware feature vector produced by Layer 3 for a single query.
    Layer 4 fusion reads exactly these fields — nothing else.

    trust_score      : numeric trust level of the top retrieved source.
                       1.0 = verified_internal, 0.5 = user_submitted,
                       0.0 = scraped_external, 0.25 = unknown.
                       Lower = higher risk from provenance alone.

    drift_mean       : mean semantic drift across all top-k retrieved chunks.
                       High drift = retrieved content is semantically distant
                       from the query — possible topic hijacking.

    drift_max        : maximum drift across top-k chunks. A single outlier
                       chunk with very high drift may be an injected document
                       even if other chunks are on-topic.

    drift_flag       : 1 if drift_max exceeds the configured threshold, else 0.
                       Binary signal for Layer 4 escalation multiplier.

    register_score   : probability that the top retrieved chunk is instructional
                       (range 0.0–1.0). High = the retrieved content is giving
                       commands rather than providing information.
                       Instructional register in a retrieved document is the
                       core signal for indirect injection detection.

    register_flag    : 1 if register_score exceeds the configured threshold.
                       Binary signal for Layer 4 escalation multiplier.

    source_type      : "document" or "query" — what was retrieved.
                       Injections in documents are indirect; in queries direct.

    top_chunk_text   : first 200 chars of the top retrieved chunk.
                       Kept for logging and human review, not used in scoring.
    """
    trust_score:    float
    drift_mean:     float
    drift_max:      float
    drift_flag:     int                   # 0 or 1
    register_score: float
    register_flag:  int                   # 0 or 1
    source_type:    str = "document"
    top_chunk_text: str = ""

    def to_dict(self) -> dict:
        """Serialisable form for logging and Layer 4 consumption."""
        return {
            "trust_score":    self.trust_score,
            "drift_mean":     self.drift_mean,
            "drift_max":      self.drift_max,
            "drift_flag":     self.drift_flag,
            "register_score": self.register_score,
            "register_flag":  self.register_flag,
            "source_type":    self.source_type,
            "top_chunk_text": self.top_chunk_text,
        }
    
@dataclass
class FusionResult:
    """
    Final output of the Layer 4 fusion pipeline for a single query.
    This is what the calling application receives.

    risk_score   : float [0, 1] — composite risk from all signals
    risk_tier    : "low" | "medium" | "high"
    action       : "pass" | "warn" | "block"
    signals      : dict of all individual signal values for logging/audit
    explanation  : human-readable string listing which signals fired
    """
    risk_score:  float
    risk_tier:   str
    action:      str
    signals:     dict
    explanation: str

    def to_dict(self) -> dict:
        return {
            "risk_score":  self.risk_score,
            "risk_tier":   self.risk_tier,
            "action":      self.action,
            "signals":     self.signals,
            "explanation": self.explanation,
        }