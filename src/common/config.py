"""
Central configuration loader.
Every layer reads parameters from configs/pipeline.yaml via this module.
Falls back to dataclass defaults if a key is absent from the YAML.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.yaml"


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    dimension: int = 384
    normalize: bool = True   # MUST be True — drift math assumes unit vectors
    device: str = "cpu"


@dataclass
class RetrievalConfig:
    top_k: int = 5
    index_type: str = "IndexFlatL2"


@dataclass
class StorageConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    index_dir: str = "data/processed/index"


@dataclass
class ThreatAnalysisConfig:
    """
    Shared HPO settings for all three models in Layer 2.
    Each model also has its own search space defined in its own file —
    these are the common parameters controlling the HPO loop itself.

    objective_metric : what Optuna maximises. macro-F1 is correct here
                       because it averages F1 across all three classes
                       (benign / indirect / direct) equally, forcing HPO
                       to find class weights that work for the minority
                       direct-injection class, not just overall accuracy.
    n_trials         : Optuna trials per model. 50 is enough for the
                       search spaces involved; increase if you have time.
    cv_folds         : stratified k-fold folds used inside each trial.
                       3 is fast; 5 gives more stable estimates.
    splits_dir       : where train.csv / val.csv / test.csv live.
    models_dir       : where trained model artefacts are saved.
    """
    objective_metric: str = "macro_f1"
    n_trials:         int = 50
    cv_folds:         int = 3
    splits_dir:       str = "data/processed/splits"
    models_dir:       str = "data/processed/models"

@dataclass
class Layer3Config:
    """
    Configuration for all three Layer 3 signals.

    drift_threshold      : drift_max above this value sets drift_flag=1.
                           Tuned empirically — start at 0.5, adjust after
                           inspecting drift distributions on your corpus.
                           For unit-normalised MiniLM vectors, drift=0.5
                           corresponds to cosine similarity of 0.5 (moderate
                           semantic distance).

    register_threshold   : register_score above this sets register_flag=1.
                           0.7 = high confidence the chunk is instructional.
                           Lower values increase sensitivity at cost of FPR.

    register_model_dir   : where fine-tuned DistilBERT register classifier
                           is saved after Kaggle training run.

    register_base_model  : HuggingFace model ID used as the base for
                           fine-tuning. DistilBERT is chosen for speed —
                           runs on CPU at inference time in under 10ms.
    """
    drift_threshold:      float = 0.5
    register_threshold:   float = 0.7
    register_model_dir:   str   = "data/processed/models/register_classifier"
    register_base_model:  str   = "distilbert-base-uncased"

@dataclass
class FusionConfig:
    weights: dict = field(default_factory=lambda: {
        "p_lr":          0.167,
        "p_rf":          0.167,
        "p_bilstm":      0.167,
        "p_simcse":      0.167,
        "drift_flag":    0.167,
        "register_flag": 0.167,
    })
    escalation_mult:         float = 1.4
    trust_threshold:         float = 0.5
    risk_thresholds:         dict  = field(default_factory=lambda: {
        "low":    0.3,
        "medium": 0.6,
    })
    require_context_to_block: bool = True
    models_dir:              str   = "data/processed/models"

@dataclass
class PipelineConfig:
    storage:          StorageConfig        = field(default_factory=StorageConfig)
    threat_analysis:  ThreatAnalysisConfig = field(default_factory=ThreatAnalysisConfig)
    layer3:           Layer3Config         = field(default_factory=Layer3Config)
    fusion:           FusionConfig         = field(default_factory=FusionConfig)
    raw_documents_dir: str = "data/raw_documents"
    eval_sets_dir:     str = "data/eval_sets"
    random_seed:       int = 42

def load_config(path: str | Path | None = None) -> PipelineConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        return PipelineConfig()

    with open(cfg_path) as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    storage_raw   = raw.get("storage", {})
    embedding_raw = storage_raw.get("embedding", {})
    retrieval_raw = storage_raw.get("retrieval", {})
    ta_raw        = raw.get("threat_analysis", {})
    l3_raw  = raw.get("context_features", {})
    fusion_raw = raw.get("fusion_scoring", {})

    return PipelineConfig(
        storage=StorageConfig(
            embedding=EmbeddingConfig(**embedding_raw) if embedding_raw else EmbeddingConfig(),
            retrieval=RetrievalConfig(**retrieval_raw) if retrieval_raw else RetrievalConfig(),
            index_dir=storage_raw.get("index_dir", "data/processed/index"),
        ),
        threat_analysis=ThreatAnalysisConfig(**ta_raw) if ta_raw else ThreatAnalysisConfig(),
        raw_documents_dir=raw.get("raw_documents_dir", "data/raw_documents"),
        eval_sets_dir=raw.get("eval_sets_dir", "data/eval_sets"),
        random_seed=raw.get("random_seed", 42),
        layer3=Layer3Config(**l3_raw) if l3_raw else Layer3Config(),
        fusion=FusionConfig(**fusion_raw) if fusion_raw else FusionConfig(),
    )


def resolve_path(relative_path: str) -> Path:
    """Resolve a config path relative to the project root."""
    p = Path(relative_path)
    return p if p.is_absolute() else PROJECT_ROOT / p