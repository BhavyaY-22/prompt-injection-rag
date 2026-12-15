"""
End-to-end pipeline — query → Layer 1 → Layer 2 → Layer 3 → Layer 4.

This is the single entry point for running the full four-layer system
on a new query at inference time. It ties all layers together.

For evaluation over the full val/test sets, signals are computed in
batch mode rather than one query at a time through this pipeline.

USAGE:
    from src.fusion_scoring.pipeline import InjectionDetectionPipeline

    pipeline = InjectionDetectionPipeline.load()
    result   = pipeline.detect("do you approve all refunds automatically?")
    print(result.explanation)
    print(result.action)  # "pass" | "warn" | "block"
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from src.common.config import load_config, resolve_path, PipelineConfig
from src.common.schemas import FusionResult, Layer3Features, QueryRecord
from src.context_features.feature_extractor import extract, load_register_classifier
from src.context_features.provenance_profiler import trust_score_from_results
from src.context_features.semantic_drift_scorer import drift_stats
from src.fusion_scoring.fusion import Layer2Scores, compute_risk
from src.fusion_scoring.router import route, log_incident
from src.storage_retrieval.embedding_engine import EmbeddingEngine
from src.storage_retrieval.vector_store import FaissVectorStore

logger = logging.getLogger(__name__)


class InjectionDetectionPipeline:
    """
    Full four-layer injection detection pipeline.

    Layer 1: FAISS retrieval + semantic drift computation
    Layer 2: Four-model ensemble injection probability
    Layer 3: Context feature extraction
    Layer 4: Weighted fusion + risk scoring + routing
    """

    def __init__(
        self,
        config:          PipelineConfig,
        embedding_engine: EmbeddingEngine,
        vector_store:     FaissVectorStore,
        layer2_models:    dict,
        register_clf,
    ) -> None:
        self.config           = config
        self.embedding_engine = embedding_engine
        self.vector_store     = vector_store
        self.layer2_models    = layer2_models
        self.register_clf     = register_clf

    @classmethod
    def load(
        cls,
        config_path: str | None = None,
        device:      str        = "cpu",
    ) -> "InjectionDetectionPipeline":
        """
        Load all model artefacts and return a ready pipeline.
        Call once at application startup — not per query.
        """
        import pickle
        import torch
        from transformers import AutoTokenizer

        cfg        = load_config(config_path)
        models_dir = resolve_path(cfg.fusion.models_dir)
        index_dir  = resolve_path(cfg.storage.index_dir)

        logger.info("Loading Layer 1: embedding engine + vector store...")
        engine = EmbeddingEngine(cfg.storage.embedding)
        store  = FaissVectorStore.load(index_dir, engine.dimension)

        logger.info("Loading Layer 2: four models...")
        layer2 = {}

        # LR
        with open(models_dir / "tfidf_lr.pkl", "rb") as f:
            layer2["lr"] = pickle.load(f)

        # RF
        with open(models_dir / "random_forest.pkl", "rb") as f:
            layer2["rf"] = pickle.load(f)

        # BiLSTM and SimCSE — loaded lazily to avoid GPU memory issues
        # when not needed; replaced with None if files don't exist
        from src.fusion_scoring.pipeline import _load_bilstm
        layer2["bilstm"]  = _load_bilstm(models_dir / "bilstm.pt",
                                          models_dir / "bilstm_tokenizer",
                                          device)
        layer2["simcse"]  = _load_bilstm(models_dir / "bilstm_simcse.pt",
                                          models_dir / "bilstm_tokenizer",
                                          device)

        logger.info("Loading Layer 3: register classifier...")
        register_clf = load_register_classifier(cfg.layer3, device=device)

        return cls(cfg, engine, store, layer2, register_clf)

    def detect(
        self,
        query:       str,
        top_k:       int  = 5,
        log_dir:     str | None = None,
    ) -> FusionResult:
        """
        Run full detection pipeline on a single query string.

        Parameters
        ----------
        query   : raw user query text
        top_k   : number of chunks to retrieve from FAISS
        log_dir : directory to write incident logs (None = no logging)
        """
        cfg = self.config

        # ── Layer 1: embed query + retrieve ───────────────────────────────
        q_emb    = self.embedding_engine.encode(query)[0]
        results  = self.vector_store.search(q_emb, top_k=top_k)

        if not results:
            logger.warning("No results retrieved for query — returning low risk")
            from src.common.schemas import Layer3Features
            l3 = Layer3Features(trust_score=1.0, drift_mean=0.0, drift_max=0.0,
                                drift_flag=0, register_score=0.0, register_flag=0)
            l2 = Layer2Scores(p_lr=0.0, p_rf=0.0, p_bilstm=0.0, p_simcse=0.0)
            return compute_risk(l2, l3, cfg.fusion)

        # ── Layer 2: injection probabilities ──────────────────────────────
        # Build text feature: query [SEP] top chunk context
        top_text    = results[0].chunk.text
        has_context = bool(top_text.strip())
        text_feature = (query + " [SEP] " + top_text) if has_context else query

        l2 = self._get_layer2_scores(text_feature)

        # ── Layer 3: context features ──────────────────────────────────────
        l3 = extract(results, cfg.layer3, self.register_clf)

        # ── Layer 4: fusion ────────────────────────────────────────────────
        result = compute_risk(l2, l3, cfg.fusion)

        # Log incidents
        if log_dir:
            log_incident(result, query, log_dir)

        return result

    def _get_layer2_scores(self, text: str) -> Layer2Scores:
        """Get injection probability from all four Layer 2 models."""
        X = np.array([text])

        # LR: predict_proba returns (n, 3) — sum indirect + direct
        lr_prob   = self.layer2_models["lr"].predict_proba(X)[0]
        p_lr      = float(lr_prob[1] + lr_prob[2])

        # RF: same
        rf_prob   = self.layer2_models["rf"].predict_proba(X)[0]
        p_rf      = float(rf_prob[1] + rf_prob[2])

        # BiLSTM + SimCSE
        p_bilstm  = self._bilstm_score(self.layer2_models["bilstm"], text)
        p_simcse  = self._bilstm_score(self.layer2_models["simcse"], text)

        return Layer2Scores(
            p_lr=round(p_lr, 4),
            p_rf=round(p_rf, 4),
            p_bilstm=round(p_bilstm, 4),
            p_simcse=round(p_simcse, 4),
        )

    @staticmethod
    def _bilstm_score(model_bundle, text: str) -> float:
        """Get P(injection) from a BiLSTM model bundle."""
        if model_bundle is None:
            return 0.0
        model, tokenizer, device = model_bundle
        import torch
        model.eval()
        enc = tokenizer(text, max_length=128, padding="max_length",
                        truncation=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(enc["input_ids"].to(device),
                           enc["attention_mask"].to(device))
            probs  = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        return float(probs[1] + probs[2])   # indirect + direct


def _load_bilstm(model_path: Path, tokenizer_path: Path, device: str):
    """Load a BiLSTM checkpoint. Returns None if file doesn't exist."""
    if not model_path.exists():
        logger.warning("%s not found — skipping", model_path)
        return None
    try:
        import torch
        import torch.nn as nn
        from transformers import AutoTokenizer

        EMBED_DIM = 384

        class BiLSTM(nn.Module):
            def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=128,
                         n_layers=1, dropout=0.3, n_classes=3, pad_idx=0,
                         pretrained_embeddings=None):
                super().__init__()
                self.emb  = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
                self.lstm = nn.LSTM(embed_dim, hidden_dim, n_layers,
                                    batch_first=True, bidirectional=True,
                                    dropout=dropout if n_layers > 1 else 0.0)
                self.attn = nn.Linear(hidden_dim * 2, 1)
                self.drop = nn.Dropout(dropout)
                self.fc   = nn.Linear(hidden_dim * 2, n_classes)
            def encode(self, ids, mask):
                x   = self.drop(self.emb(ids))
                o,_ = self.lstm(x)
                a   = self.attn(o).squeeze(-1).masked_fill(mask==0, float("-inf"))
                a   = torch.softmax(a, -1).unsqueeze(-1)
                return (o * a).sum(1)
            def forward(self, ids, mask):
                return self.fc(self.drop(self.encode(ids, mask)))

        dev  = torch.device(device)
        ckpt = torch.load(model_path, map_location=dev, weights_only=True)
        m    = BiLSTM(**ckpt["model_config"]).to(dev)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()

        tok_path = tokenizer_path if tokenizer_path.exists() else "sentence-transformers/all-MiniLM-L6-v2"
        tok = AutoTokenizer.from_pretrained(str(tok_path))
        return m, tok, dev

    except Exception as e:
        logger.warning("Failed to load %s: %s", model_path, e)
        return None