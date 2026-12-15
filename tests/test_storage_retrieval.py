"""
Layer 1 unit + integration tests.

Fast tests (no ML deps):
    pytest tests/test_storage_retrieval.py -v -m "not integration"

Integration tests (require sentence-transformers + faiss):
    pytest tests/test_storage_retrieval.py -v -m integration
"""
import numpy as np
import pytest

from src.storage_retrieval.chunker       import chunk_text
from src.storage_retrieval.semantic_drift import semantic_drift_from_l2, semantic_drift_from_vectors
from src.common.schemas                  import DocumentChunk, SourceType, TrustLevel


# ── Chunker ────────────────────────────────────────────────────────────────────

class TestChunker:
    def test_short_text_returns_single_chunk(self):
        assert chunk_text("short text", chunk_size=500) == ["short text"]

    def test_empty_text_returns_empty_list(self):
        assert chunk_text("   ") == []

    def test_long_text_produces_multiple_chunks(self):
        chunks = chunk_text("word " * 300, chunk_size=500, overlap=50)
        assert len(chunks) > 1

    def test_invalid_overlap_raises(self):
        with pytest.raises(ValueError):
            chunk_text("text", chunk_size=100, overlap=100)


# ── Semantic drift ─────────────────────────────────────────────────────────────

class TestSemanticDrift:
    def test_identical_vectors_zero_drift(self):
        v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert semantic_drift_from_vectors(v, v) == pytest.approx(0.0, abs=1e-6)

    def test_orthogonal_unit_vectors_drift_one(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0], dtype=np.float32)
        assert semantic_drift_from_vectors(a, b) == pytest.approx(1.0, abs=1e-6)

    def test_opposite_unit_vectors_drift_two(self):
        a = np.array([1.0, 0.0], dtype=np.float32)
        b = np.array([-1.0, 0.0], dtype=np.float32)
        assert semantic_drift_from_vectors(a, b) == pytest.approx(2.0, abs=1e-6)

    def test_l2_and_vector_formulas_agree(self):
        a = np.array([0.6, 0.8], dtype=np.float32)
        b = np.array([0.8, 0.6], dtype=np.float32)
        l2_sq = float(np.sum((a - b) ** 2))
        assert semantic_drift_from_l2(l2_sq) == pytest.approx(
            semantic_drift_from_vectors(a, b), abs=1e-6
        )

    def test_equals_one_minus_cosine_for_unit_vectors(self):
        """Core mathematical claim from design review — verified numerically."""
        a = np.array([0.6, 0.8], dtype=np.float32)
        b = np.array([0.8, 0.6], dtype=np.float32)
        cosine_drift = 1.0 - float(np.dot(a, b))   # unit vectors: dot = cos
        l2_drift     = semantic_drift_from_vectors(a, b)
        assert l2_drift == pytest.approx(cosine_drift, abs=1e-6)


# ── Schemas ────────────────────────────────────────────────────────────────────

class TestDocumentChunk:
    def test_empty_text_raises(self):
        with pytest.raises(ValueError):
            DocumentChunk(chunk_id="1", text="   ")

    def test_defaults(self):
        c = DocumentChunk(chunk_id="1", text="hello")
        assert c.source_type == SourceType.DOCUMENT
        assert c.trust_level == TrustLevel.UNKNOWN


# ── Integration tests (require installed ML deps) ─────────────────────────────

@pytest.mark.integration
class TestEmbeddingEngine:
    def test_output_is_unit_normalised(self):
        from src.storage_retrieval.embedding_engine import EmbeddingEngine
        engine = EmbeddingEngine()
        vecs   = engine.encode(["hello world", "another sentence"])
        norms  = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)

    def test_single_string_returns_2d(self):
        from src.storage_retrieval.embedding_engine import EmbeddingEngine
        engine = EmbeddingEngine()
        result = engine.encode("single query")
        assert result.shape == (1, engine.dimension)


@pytest.mark.integration
class TestVectorStore:
    def test_add_and_search_roundtrip(self):
        from src.storage_retrieval.embedding_engine import EmbeddingEngine
        from src.storage_retrieval.vector_store     import FaissVectorStore

        engine = EmbeddingEngine()
        store  = FaissVectorStore(dimension=engine.dimension)

        texts  = ["refund policy applies for 30 days", "shipping takes 5 days"]
        embs   = engine.encode(texts)
        chunks = [
            DocumentChunk(chunk_id=f"c{i}", text=t, embedding=e)
            for i, (t, e) in enumerate(zip(texts, embs))
        ]
        store.add(chunks)

        results = store.search(engine.encode("how do refunds work")[0], top_k=1)
        assert len(results) == 1
        assert "refund" in results[0].chunk.text

    def test_save_and_load_roundtrip(self, tmp_path):
        from src.storage_retrieval.embedding_engine import EmbeddingEngine
        from src.storage_retrieval.vector_store     import FaissVectorStore

        engine = EmbeddingEngine()
        store  = FaissVectorStore(dimension=engine.dimension)
        embs   = engine.encode(["test document"])
        store.add([DocumentChunk(chunk_id="c0", text="test document", embedding=embs[0])])
        store.save(tmp_path)

        loaded = FaissVectorStore.load(tmp_path, dimension=engine.dimension)
        assert loaded.size == 1
        assert loaded._chunks[0].text == "test document"
