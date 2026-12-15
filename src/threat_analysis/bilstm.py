"""
BiLSTM — Layer 2 Step 3.

ROLE IN THE COMPARISON LADDER:
  Steps 1 and 2 established that model complexity (LR → RF) does not
  close the generalisation gap when features are bag-of-words.
  Step 3 changes the feature representation: from TF-IDF token counts
  to pretrained token embeddings processed as a sequence.

  This isolates exactly one variable vs Step 2: feature representation.
  Any F1 or cross-dataset improvement is attributable to:
    a) Pretrained semantic embeddings (words with similar meaning
       have similar vectors, so novel phrasing generalises better)
    b) Sequential processing (word order carries injection signal
       that bag-of-words destroys — "ignore previous instructions"
       vs "instructions to ignore previous [content]" are identical
       to TF-IDF but different to a sequence model)

ARCHITECTURE:
  Embedding → BiLSTM → Attention → Dropout → Linear(3)

  Embedding  : per-token vectors from all-MiniLM-L6-v2 tokenizer
               (dim=384, frozen — we use pretrained knowledge,
               not learn embeddings from 51k examples which would
               underfit given the vocabulary size)
  BiLSTM     : 1-2 layers, hidden_dim searched by HPO
               Bidirectional: reads sequence left→right AND right→left
               capturing both "ignore [what came before]" and
               "[what follows] should override"
  Attention  : learned weighted sum over BiLSTM hidden states
               so the model can focus on the injection-bearing
               positions rather than using only the final state
  Dropout    : regularisation, rate searched by HPO
  Linear(3)  : maps to 3 classes (benign / indirect / direct)

HPO via Optuna:
  Searches jointly over architecture params AND class weights.
  Runs on full model (no feature-space switching unlike RF).
  Each trial: train for `hpo_epochs` epochs, evaluate on val set.
  Objective: macro-F1 on validation set.

  Search space:
    hidden_dim    : 64, 128, 256
    n_layers      : 1, 2
    dropout       : 0.2 → 0.5
    lr            : 1e-4 → 1e-2 (log scale)
    weight_decay  : 1e-5 → 1e-2 (log scale)
    batch_size    : 32, 64, 128
    w_benign      : 0.5 → 3.0
    w_indirect    : 0.5 → 3.0
    w_direct      : 0.5 → 6.0

USAGE (GPU recommended for practical training time):
    python -m src.threat_analysis.bilstm
    python -m src.threat_analysis.bilstm --predict-only  (CPU fine for inference)
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from src.common.config import load_config, resolve_path
from src.threat_analysis.evaluate import evaluate, compare_models
from src.threat_analysis.shared_dataset import (
    LABEL_MAP, INT_TO_LABEL, load_splits, class_distribution,
)

logger = logging.getLogger(__name__)

MODEL_NAME    = "bilstm"
MODEL_FILE    = "bilstm.pt"
PARAMS_FILE   = "bilstm_best_params.json"
TOKENIZER_ID  = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LEN   = 128    # covers query + [SEP] + context for most examples
EMBED_DIM     = 384    # all-MiniLM-L6-v2 hidden size


# ── Dataset ───────────────────────────────────────────────────────────────────

class InjectionDataset(Dataset):
    """
    Tokenises text on-the-fly and returns input_ids + attention_mask + label.
    Stores raw texts to avoid holding all tokenised tensors in RAM at once.
    """
    def __init__(
        self,
        texts:     np.ndarray,
        labels:    np.ndarray,
        tokenizer,
        max_len:   int = MAX_SEQ_LEN,
    ) -> None:
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ── Model ─────────────────────────────────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    """
    BiLSTM with attention over hidden states for injection classification.

    Frozen embedding layer: we use the tokenizer's vocab but load
    pretrained embeddings from all-MiniLM-L6-v2's embedding matrix.
    Freezing prevents catastrophic forgetting of pretrained knowledge
    on a relatively small dataset (51k examples).
    """
    def __init__(
        self,
        vocab_size:  int,
        embed_dim:   int   = EMBED_DIM,
        hidden_dim:  int   = 128,
        n_layers:    int   = 1,
        dropout:     float = 0.3,
        n_classes:   int   = 3,
        pad_idx:     int   = 0,
        pretrained_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False   # frozen

        self.bilstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        # Attention: learns which positions to focus on
        self.attention = nn.Linear(hidden_dim * 2, 1)

        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)

    def forward(
        self,
        input_ids:      torch.Tensor,   # (batch, seq_len)
        attention_mask: torch.Tensor,   # (batch, seq_len)
    ) -> torch.Tensor:                  # (batch, n_classes)

        # Embed
        x = self.dropout(self.embedding(input_ids))   # (batch, seq_len, embed_dim)

        # BiLSTM
        lstm_out, _ = self.bilstm(x)                  # (batch, seq_len, hidden*2)

        # Attention — mask padding positions with -inf before softmax
        attn_scores = self.attention(lstm_out).squeeze(-1)          # (batch, seq_len)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, float("-inf"))
        attn_weights = torch.softmax(attn_scores, dim=-1).unsqueeze(-1)  # (batch, seq_len, 1)

        # Weighted sum
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden*2)

        return self.classifier(self.dropout(context))   # (batch, n_classes)


# ── Pretrained embedding matrix ───────────────────────────────────────────────

def load_pretrained_embeddings(
    tokenizer,
    device: torch.device,
) -> torch.Tensor:
    """
    Load the embedding matrix from all-MiniLM-L6-v2.
    Returns a (vocab_size, 384) tensor to initialise BiLSTM's embedding layer.

    Using the transformer's own embedding matrix means token representations
    are already pretrained on large corpora — BiLSTM inherits this knowledge
    without needing to learn embeddings from scratch on 51k examples.
    """
    from transformers import AutoModel
    logger.info("Loading pretrained embeddings from %s...", TOKENIZER_ID)
    transformer = AutoModel.from_pretrained(TOKENIZER_ID)
    embeddings  = transformer.embeddings.word_embeddings.weight.data.clone()
    del transformer
    logger.info("Pretrained embedding matrix: %s", embeddings.shape)
    return embeddings.to(device)


# ── Training utilities ────────────────────────────────────────────────────────

def _make_weighted_sampler(
    y_train: np.ndarray,
    class_weights: dict[int, float],
) -> WeightedRandomSampler:
    """
    Per-sample weights for WeightedRandomSampler so each batch reflects
    the HPO-tuned class weights rather than the raw dataset distribution.
    This is the PyTorch equivalent of sklearn's class_weight parameter.
    """
    sample_weights = np.array([class_weights[label] for label in y_train])
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights).float(),
        num_samples=len(sample_weights),
        replacement=True,
    )


def _train_epoch(
    model:      BiLSTMClassifier,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    criterion:  nn.CrossEntropyLoss,
    device:     torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def _evaluate_epoch(
    model:  BiLSTMClassifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (y_true, y_pred) arrays over the full loader."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"]
            logits         = model(input_ids, attention_mask)
            preds          = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


# ── HPO objective ─────────────────────────────────────────────────────────────

def _objective(
    trial:       optuna.Trial,
    X_train:     np.ndarray,
    y_train:     np.ndarray,
    X_val:       np.ndarray,
    y_val:       np.ndarray,
    tokenizer,
    pretrained_embeddings: torch.Tensor,
    device:      torch.device,
    seed:        int,
    hpo_epochs:  int = 3,
) -> float:
    """
    Each trial: build model → train hpo_epochs → evaluate on val → return macro-F1.
    3 epochs is enough signal to distinguish good from bad hyperparameter regions
    without paying the cost of full training per trial.
    """
    torch.manual_seed(seed + trial.number)

    # ── Architecture hyperparameters ──────────────────────────────────────
    hidden_dim   = trial.suggest_categorical("hidden_dim",  [64, 128, 256])
    n_layers     = trial.suggest_int("n_layers",             1, 2)
    dropout      = trial.suggest_float("dropout",            0.2, 0.5)
    lr           = trial.suggest_float("lr",                 1e-4, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay",       1e-5, 1e-2, log=True)
    batch_size   = trial.suggest_categorical("batch_size",  [32, 64, 128])

    # ── Per-class weights ─────────────────────────────────────────────────
    w_benign   = trial.suggest_float("w_benign",   0.5, 3.0)
    w_indirect = trial.suggest_float("w_indirect", 0.5, 3.0)
    w_direct   = trial.suggest_float("w_direct",   0.5, 6.0)

    class_weights = {
        LABEL_MAP["benign"]:   w_benign,
        LABEL_MAP["indirect"]: w_indirect,
        LABEL_MAP["direct"]:   w_direct,
    }

    # ── Datasets + loaders ────────────────────────────────────────────────
    train_ds = InjectionDataset(X_train, y_train, tokenizer)
    val_ds   = InjectionDataset(X_val,   y_val,   tokenizer)

    sampler    = _make_weighted_sampler(y_train, class_weights)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False,
        num_workers=2, pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────
    vocab_size = len(tokenizer)
    model = BiLSTMClassifier(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        dropout=dropout,
        pretrained_embeddings=pretrained_embeddings,
        pad_idx=tokenizer.pad_token_id,
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    # Loss does NOT use class_weight — WeightedRandomSampler handles it instead
    # Using both would double-count the weight adjustment
    criterion = nn.CrossEntropyLoss()

    # ── Train hpo_epochs ──────────────────────────────────────────────────
    for epoch in range(hpo_epochs):
        _train_epoch(model, train_loader, optimizer, criterion, device)

        # Optuna pruning: report intermediate val F1 after each epoch
        _, y_pred = _evaluate_epoch(model, val_loader, device)
        from sklearn.metrics import f1_score
        interim_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        trial.report(interim_f1, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    _, y_pred = _evaluate_epoch(model, val_loader, device)
    from sklearn.metrics import f1_score
    return f1_score(y_val, y_pred, average="macro", zero_division=0)


# ── Full training ─────────────────────────────────────────────────────────────

def train(
    X_train:    np.ndarray,
    y_train:    np.ndarray,
    X_val:      np.ndarray,
    y_val:      np.ndarray,
    n_trials:   int = 20,
    hpo_epochs: int = 3,
    full_epochs: int = 15,
    seed:       int = 42,
    models_dir: str | Path = "data/processed/models",
    device_str: str = "auto",
) -> tuple[BiLSTMClassifier, dict[str, Any]]:
    """
    Two-stage training:
      Stage 1 — HPO: find best hyperparameters using hpo_epochs per trial
      Stage 2 — Full train: train best config for full_epochs on full data
    """
    models_dir = resolve_path(str(models_dir))
    models_dir.mkdir(parents=True, exist_ok=True)

    # Device selection
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"\n[BiLSTM] Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load tokenizer + pretrained embeddings once — shared across all trials
    tokenizer            = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    pretrained_embeddings = load_pretrained_embeddings(tokenizer, device)

    print(f"\n[BiLSTM] Training set : {len(X_train):,} examples")
    print(f"  Class dist          : {class_distribution(y_train)}")
    print(f"  Vocab size          : {len(tokenizer):,}")
    print(f"  Max seq len         : {MAX_SEQ_LEN}")
    print(f"\n[BiLSTM] Running {n_trials} HPO trials ({hpo_epochs} epochs each)...")

    # ── Stage 1: HPO ──────────────────────────────────────────────────────
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=1,
        ),
    )
    study.optimize(
        lambda trial: _objective(
            trial, X_train, y_train, X_val, y_val,
            tokenizer, pretrained_embeddings, device, seed, hpo_epochs,
        ),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = study.best_params
    best_hpo_f1 = study.best_value
    print(f"\n  Best HPO macro-F1 : {best_hpo_f1:.4f}")
    print(f"  Best params       : {json.dumps(best_params, indent=4)}")

    # ── Stage 2: full training with best params ───────────────────────────
    print(f"\n[BiLSTM] Full training: {full_epochs} epochs with best params...")

    class_weights = {
        LABEL_MAP["benign"]:   best_params["w_benign"],
        LABEL_MAP["indirect"]: best_params["w_indirect"],
        LABEL_MAP["direct"]:   best_params["w_direct"],
    }

    train_ds   = InjectionDataset(X_train, y_train, tokenizer)
    val_ds     = InjectionDataset(X_val,   y_val,   tokenizer)
    sampler    = _make_weighted_sampler(y_train, class_weights)
    train_loader = DataLoader(
        train_ds,
        batch_size=best_params["batch_size"],
        sampler=sampler,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False,
        num_workers=2, pin_memory=(device.type == "cuda"),
    )

    best_model = BiLSTMClassifier(
        vocab_size=len(tokenizer),
        hidden_dim=best_params["hidden_dim"],
        n_layers=best_params["n_layers"],
        dropout=best_params["dropout"],
        pretrained_embeddings=pretrained_embeddings,
        pad_idx=tokenizer.pad_token_id,
    ).to(device)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, best_model.parameters()),
        lr=best_params["lr"],
        weight_decay=best_params["weight_decay"],
    )
    # Cosine annealing: smoothly decays lr over full_epochs
    # helps BiLSTM converge without oscillating near the minimum
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=full_epochs
    )
    criterion = nn.CrossEntropyLoss()

    best_val_f1   = 0.0
    best_state    = None
    patience      = 4      # early stopping: stop if no improvement for 4 epochs
    no_improve    = 0

    for epoch in range(full_epochs):
        train_loss = _train_epoch(best_model, train_loader, optimizer, criterion, device)
        scheduler.step()

        y_true_v, y_pred_v = _evaluate_epoch(best_model, val_loader, device)
        from sklearn.metrics import f1_score
        val_f1 = f1_score(y_true_v, y_pred_v, average="macro", zero_division=0)

        print(f"  Epoch {epoch+1:2d}/{full_epochs} | loss={train_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state  = {k: v.cpu().clone() for k, v in best_model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    # Restore best checkpoint
    best_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"\n  Best val macro-F1 : {best_val_f1:.4f}")

    # ── Val evaluation ────────────────────────────────────────────────────
    val_metrics = _run_evaluate(
        best_model, val_loader, device, "val", models_dir
    )

    # ── Save model + tokenizer + params ──────────────────────────────────
    torch.save({
        "model_state_dict": best_model.state_dict(),
        "model_config": {
            "vocab_size":  len(tokenizer),
            "hidden_dim":  best_params["hidden_dim"],
            "n_layers":    best_params["n_layers"],
            "dropout":     best_params["dropout"],
            "pad_idx":     tokenizer.pad_token_id,
        },
    }, models_dir / MODEL_FILE)

    # Save tokenizer alongside model so inference works without re-specifying it
    tokenizer.save_pretrained(str(models_dir / "bilstm_tokenizer"))

    saved_params = {
        **best_params,
        "best_hpo_macro_f1":  best_hpo_f1,
        "best_val_macro_f1":  best_val_f1,
        "val_fpr_benign":     val_metrics["fpr_benign"],
        "hpo_epochs":         hpo_epochs,
        "full_epochs":        full_epochs,
        "n_trials":           n_trials,
        "seed":               seed,
        "device":             str(device),
    }
    with open(models_dir / PARAMS_FILE, "w") as f:
        json.dump(saved_params, f, indent=2)

    logger.info("BiLSTM saved to %s", models_dir / MODEL_FILE)
    return best_model, saved_params


# ── Inference helpers ─────────────────────────────────────────────────────────

def load_model(
    models_dir: str | Path = "data/processed/models",
    device_str: str = "auto",
) -> tuple[BiLSTMClassifier, Any, torch.device]:
    """Returns (model, tokenizer, device)."""
    models_dir = resolve_path(str(models_dir))

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    checkpoint = torch.load(
        models_dir / MODEL_FILE,
        map_location=device,
        weights_only=True,
    )
    cfg   = checkpoint["model_config"]
    model = BiLSTMClassifier(**cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(str(models_dir / "bilstm_tokenizer"))
    return model, tokenizer, device


def _run_evaluate(
    model:      BiLSTMClassifier,
    loader:     DataLoader,
    device:     torch.device,
    split_name: str,
    output_dir: Path,
) -> dict:
    y_true, y_pred = _evaluate_epoch(model, loader, device)
    return evaluate(
        model_name=MODEL_NAME,
        y_true=y_true,
        y_pred=y_pred,
        split_name=split_name,
        output_dir=output_dir,
    )


def predict(
    texts:      list[str],
    models_dir: str | Path = "data/processed/models",
) -> list[str]:
    model, tokenizer, device = load_model(models_dir)
    ds     = InjectionDataset(np.array(texts), np.zeros(len(texts), dtype=np.int64), tokenizer)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    _, y_pred = _evaluate_epoch(model, loader, device)
    return [INT_TO_LABEL[int(l)] for l in y_pred]


def predict_proba(
    texts:      list[str],
    models_dir: str | Path = "data/processed/models",
) -> np.ndarray:
    model, tokenizer, device = load_model(models_dir)
    model.eval()
    ds     = InjectionDataset(np.array(texts), np.zeros(len(texts), dtype=np.int64), tokenizer)
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["input_ids"].to(device),
                batch["attention_mask"].to(device),
            )
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
    return np.vstack(all_probs)


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train BiLSTM with HPO.")
    parser.add_argument("--n-trials",    type=int,  default=20)
    parser.add_argument("--hpo-epochs",  type=int,  default=3)
    parser.add_argument("--full-epochs", type=int,  default=15)
    parser.add_argument("--splits-dir",  default=None)
    parser.add_argument("--models-dir",  default=None)
    parser.add_argument("--device",      default="auto")
    parser.add_argument("--predict-only", action="store_true")
    parser.add_argument("--config",      default=None)
    args = parser.parse_args()

    cfg        = load_config(args.config)
    ta         = cfg.threat_analysis
    splits_dir = args.splits_dir or ta.splits_dir
    models_dir = args.models_dir or ta.models_dir
    seed       = cfg.random_seed

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits(splits_dir)

    if args.predict_only:
        print("[BiLSTM] Loading saved model...")
        model, tokenizer, device = load_model(models_dir, args.device)
    else:
        model, _ = train(
            X_train, y_train, X_val, y_val,
            n_trials=args.n_trials,
            hpo_epochs=args.hpo_epochs,
            full_epochs=args.full_epochs,
            seed=seed,
            models_dir=models_dir,
            device_str=args.device,
        )
        _, tokenizer, device = load_model(models_dir, args.device)

    # Test evaluation
    print("\n[BiLSTM] Evaluating on test set...")
    models_dir_path = resolve_path(models_dir)
    test_ds     = InjectionDataset(X_test, y_test, tokenizer)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    test_metrics = _run_evaluate(model, test_loader, device, "test", models_dir_path)

    # Three-model comparison
    results = []
    for fname in ["tfidf_lr_test_metrics.json", "random_forest_test_metrics.json"]:
        p = models_dir_path / fname
        if p.exists():
            results.append(json.loads(p.read_text()))
    results.append(test_metrics)
    if len(results) > 1:
        compare_models(results)


if __name__ == "__main__":
    main()