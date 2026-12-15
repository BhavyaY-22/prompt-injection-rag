"""
Embedding engine — wraps all-MiniLM-L6-v2 with an enforced normalisation
guarantee. Unit normalisation is load-bearing: Layer 1 retrieval (L2) and
Layer 3 drift scoring are mathematically equivalent ONLY when ||v|| = 1.
"""
from __future__ import annotations

import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from src.common.config import EmbeddingConfig

logger = logging.getLogger(__name__)
_NORM_TOL = 1e-4


class EmbeddingEngine:
    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()
        logger.info("Loading embedding model: %s", self.config.model_name)
        self._model = SentenceTransformer(
            self.config.model_name, device=self.config.device
        )
        actual_dim = self._model.get_sentence_embedding_dimension()
        if actual_dim != self.config.dimension:
            raise ValueError(
                f"Config dimension {self.config.dimension} != "
                f"model output dimension {actual_dim}. Fix pipeline.yaml."
            )

    def encode(self, texts: list[str] | str) -> np.ndarray:
        """
        Encode one or more strings → unit-normalised float32 array (n, 384).
        Always returns 2-D even for a single string input.
        """
        single = isinstance(texts, str)
        text_list = [texts] if single else list(texts)
        if not text_list:
            raise ValueError("encode() received an empty input.")

        vecs = self._model.encode(
            text_list,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        if self.config.normalize:
            self._assert_unit_norm(vecs)
        return vecs

    @staticmethod
    def _assert_unit_norm(vecs: np.ndarray) -> None:
        """
        Hard guardrail: if normalisation ever breaks silently (library update,
        config change) this raises immediately instead of corrupting drift
        scores downstream.
        """
        norms = np.linalg.norm(vecs, axis=1)
        bad   = np.abs(norms - 1.0) > _NORM_TOL
        if np.any(bad):
            idx = np.where(bad)[0]
            raise AssertionError(
                f"{len(idx)} embedding(s) not unit-normalised "
                f"(e.g. index {idx[0]} has norm {norms[idx[0]]:.6f}). "
                "This breaks the L2/cosine equivalence used by semantic_drift.py."
            )

    @property
    def dimension(self) -> int:
        return self.config.dimension
