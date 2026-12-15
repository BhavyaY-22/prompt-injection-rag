"""
Semantic drift — L2-based formula replacing the original cosine version.

For unit-normalised vectors:
    ||a - b||² = 2 - 2·cos(a,b)
    drift = 1 - cos(a,b) = ||a - b||² / 2

Using the L2 value FAISS already returns removes a redundant cosine
computation and keeps retrieval ranking and drift scoring geometrically
consistent.

Range: [0, 2] for unit vectors (0 = identical, 2 = opposite directions).
In practice, expect values in [0, 1] for typical query–document pairs.
Report empirical min/max on your eval set rather than assuming [0, 1].
"""
from __future__ import annotations
import numpy as np


def semantic_drift_from_l2(l2_squared_distance: float) -> float:
    """Convert FAISS squared-L2 distance → drift score."""
    return l2_squared_distance / 2.0


def semantic_drift_from_vectors(query: np.ndarray, doc: np.ndarray) -> float:
    """Direct vector version — for tests and ad-hoc analysis."""
    return float(np.sum((query - doc) ** 2)) / 2.0
