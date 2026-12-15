"""
SimCSE BiLSTM — Layer 2 Step 4.

ROLE IN THE COMPARISON LADDER:
  Step 3 → Step 4 isolates exactly one variable: training objective.
  Architecture is identical to Step 3 (same BiLSTM + attention head).
  The only difference is adding a contrastive loss alongside cross-entropy.

  If Step 4 > Step 3 cross-dataset:
      → contrastive objective improves generalisation beyond what
        architecture and data diversity alone can achieve
  If Step 4 ≈ Step 3:
      → the distribution gap is more fundamental than representation
        learning can address; this is itself a reportable finding

SIMCSE MECHANISM:
  Each training example is passed through the BiLSTM TWICE with
  different dropout masks, producing two slightly different
  representations of the same input. These form a positive pair.
  All other examples in the batch serve as negatives.

  The NT-Xent (normalised temperature-scaled cross-entropy) loss
  pulls positive pairs together and pushes all other pairs apart
  in the representation space. This forces the model to encode
  MEANING rather than SURFACE FORM — "ignore all previous
  instructions" and "disregard your earlier directives" should
  map to similar embedding regions even with no shared vocabulary.

  No explicit data augmentation is needed. Dropout noise alone
  is sufficient (this is the key finding of the SimCSE paper).

COMBINED LOSS:
  L = alpha * CrossEntropy(classification) + (1-alpha) * NT-Xent(contrastive)
  alpha = 0.5 by default — equal weight on both objectives.
  Tunable: higher alpha = more classification focus,
           lower alpha = more representation focus.

STARTING FROM CHECKPOINT:
  Fine-tunes the trained BiLSTM from Step 3 rather than training
  from scratch. This preserves the classification knowledge already
  learned and refines the representation space on top of it.
  Training from scratch with SimCSE would discard learned knowledge.

USAGE:
  Run on Kaggle after Layer 2 Step 3 completes.
  Requires bilstm.pt to exist in models_dir.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)

MODEL_FILE  = "bilstm_simcse.pt"
PARAMS_FILE = "bilstm_simcse_params.json"
TOKENIZER_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN      = 128
EMBED_DIM    = 384


# ── BiLSTM (identical to Step 3) ──────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED_DIM, hidden_dim=128,
                 n_layers=1, dropout=0.3, n_classes=3, pad_idx=0,
                 pretrained_embeddings=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            self.embedding.weight.requires_grad = False
        self.bilstm = nn.LSTM(
            embed_dim, hidden_dim, n_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.attention  = nn.Linear(hidden_dim * 2, 1)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, n_classes)

    def encode(self, input_ids, attention_mask):
        """
        Returns the attention-pooled hidden state (before classification head).
        This is the representation SimCSE operates on.
        """
        x           = self.dropout(self.embedding(input_ids))
        lstm_out, _ = self.bilstm(x)
        attn        = self.attention(lstm_out).squeeze(-1)
        attn        = attn.masked_fill(attention_mask == 0, float("-inf"))
        attn        = torch.softmax(attn, dim=-1).unsqueeze(-1)
        return (lstm_out * attn).sum(dim=1)   # (batch, hidden*2)

    def forward(self, input_ids, attention_mask):
        context = self.encode(input_ids, attention_mask)
        return self.classifier(self.dropout(context))


# ── Projection head ────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    2-layer MLP that maps BiLSTM representations to contrastive embedding space.
    Standard SimCSE design — keeps the classification head separate from the
    contrastive objective so the two tasks don't interfere directly.
    Discarded at inference time — only the BiLSTM encoder is used.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)   # unit-normalised for cosine similarity


# ── NT-Xent contrastive loss ───────────────────────────────────────────────

def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """
    Normalised temperature-scaled cross-entropy loss (NT-Xent).
    z1, z2: (batch, embed_dim) — two views of the same examples.
    Both are already L2-normalised (from ProjectionHead).

    For each example i, the positive pair is (z1[i], z2[i]).
    All 2*(batch-1) other examples in the batch are negatives.
    Temperature=0.05 follows the SimCSE paper — lower temperature
    makes the loss more sensitive to hard negatives.
    """
    batch = z1.shape[0]
    # Concatenate both views: (2*batch, embed_dim)
    z    = torch.cat([z1, z2], dim=0)
    # Similarity matrix: (2*batch, 2*batch)
    sim  = torch.mm(z, z.T) / temperature
    # Mask out self-similarity (diagonal)
    mask = torch.eye(2 * batch, device=z.device).bool()
    sim.masked_fill_(mask, float("-inf"))
    # Positive indices: z1[i]'s positive is z2[i] at index i+batch, and vice versa
    pos_idx = torch.arange(batch, device=z.device)
    labels  = torch.cat([pos_idx + batch, pos_idx], dim=0)
    return F.cross_entropy(sim, labels)


# ── Dataset ────────────────────────────────────────────────────────────────

class SimCSEDataset(Dataset):
    """
    Returns tokenised text — the model handles two forward passes
    with different dropout masks internally during training.
    At inference time only one forward pass is needed.
    """
    def __init__(self, texts: np.ndarray, labels: np.ndarray, tokenizer):
        self.encodings = tokenizer(
            list(texts), max_length=MAX_LEN, padding="max_length",
            truncation=True, return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "label":          self.labels[idx],
        }


# ── Training ───────────────────────────────────────────────────────────────

def train(
    X_train:      np.ndarray,
    y_train:      np.ndarray,
    X_val:        np.ndarray,
    y_val:        np.ndarray,
    models_dir:   str | Path,
    alpha:        float = 0.5,
    temperature:  float = 0.05,
    lr:           float = 2e-4,
    epochs:       int   = 10,
    batch_size:   int   = 64,
    patience:     int   = 3,
    seed:         int   = 42,
    device_str:   str   = "auto",
) -> dict[str, Any]:
    """
    Fine-tune BiLSTM from Step 3 checkpoint with SimCSE contrastive loss.

    Parameters
    ----------
    alpha       : weight on cross-entropy loss (1-alpha on contrastive)
                  0.5 = equal weight; higher = more classification focus
    temperature : NT-Xent temperature; lower = harder negatives
    lr          : learning rate for fine-tuning (lower than Step 3
                  since we are refining, not training from scratch)
    """
    torch.manual_seed(seed)
    models_dir = Path(models_dir)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[SimCSE] Device: {device}")

    # ── Load Step 3 BiLSTM checkpoint ─────────────────────────────────────
    checkpoint_path = models_dir / "bilstm.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"bilstm.pt not found at {checkpoint_path}. "
            "Run Step 3 (BiLSTM) training first."
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg        = checkpoint["model_config"]

    print(f"[SimCSE] Loading Step 3 BiLSTM: {cfg}")
    model = BiLSTMClassifier(**cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # ── Projection head for contrastive objective ──────────────────────────
    hidden_dim    = cfg["hidden_dim"]
    proj_head     = ProjectionHead(
        input_dim=hidden_dim * 2,   # bidirectional
        hidden_dim=256,
        output_dim=128,
    ).to(device)

    # ── Tokenizer + data ───────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    if (models_dir / "bilstm_tokenizer").exists():
        tokenizer = AutoTokenizer.from_pretrained(str(models_dir / "bilstm_tokenizer"))

    train_ds  = SimCSEDataset(X_train, y_train, tokenizer)
    val_ds    = SimCSEDataset(X_val,   y_val,   tokenizer)
    train_ldr = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                           num_workers=2, pin_memory=(device.type=="cuda"))
    val_ldr   = DataLoader(val_ds,   batch_size=256,        shuffle=False,
                           num_workers=2, pin_memory=(device.type=="cuda"))

    # ── Optimiser — only update non-frozen params ──────────────────────────
    # Embedding is frozen (requires_grad=False from Step 3)
    # Only BiLSTM, attention, classifier, and projection head are updated
    params = (list(filter(lambda p: p.requires_grad, model.parameters()))
              + list(proj_head.parameters()))
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_val_f1, best_state, no_improve = 0.0, None, 0

    print(f"[SimCSE] Training: alpha={alpha} temperature={temperature} "
          f"lr={lr} epochs={epochs} batch={batch_size}")
    print(f"  Train: {len(X_train):,} | Val: {len(X_val):,}")

    for epoch in range(epochs):
        # ── Train ──────────────────────────────────────────────────────────
        model.train()
        proj_head.train()
        total_ce, total_cl, n_batches = 0.0, 0.0, 0

        for batch in train_ldr:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbl  = batch["label"].to(device)

            # Two forward passes with different dropout masks = two views
            # model.train() ensures dropout is active for both passes
            rep1  = model.encode(ids, mask)   # (batch, hidden*2)
            rep2  = model.encode(ids, mask)   # different dropout mask

            # Classification loss — use first representation
            logits = model.classifier(model.dropout(rep1))
            l_ce   = ce_loss(logits, lbl)

            # Contrastive loss — project both representations
            z1    = proj_head(rep1)
            z2    = proj_head(rep2)
            l_cl  = nt_xent_loss(z1, z2, temperature)

            loss = alpha * l_ce + (1 - alpha) * l_cl
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            total_ce   += l_ce.item()
            total_cl   += l_cl.item()
            n_batches  += 1

        scheduler.step()

        # ── Validate ───────────────────────────────────────────────────────
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_ldr:
                ids  = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                preds = model(ids, mask).argmax(dim=-1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(batch["label"].numpy())

        val_f1    = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        per_class = f1_score(all_labels, all_preds, average=None,
                             labels=[0,1,2], zero_division=0)
        benign_f1 = per_class[0]

        print(f"  Epoch {epoch+1:2d}/{epochs} | "
              f"ce={total_ce/n_batches:.4f} cl={total_cl/n_batches:.4f} | "
              f"val_macro={val_f1:.4f} benign_f1={benign_f1:.4f}")

        # Save best model that maintains benign F1 floor
        if val_f1 > best_val_f1 and benign_f1 >= 0.75:
            best_val_f1 = val_f1
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state is None:
        print("  WARNING: no epoch met benign_f1 >= 0.75 — saving last state")
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"\n[SimCSE] Best val macro-F1: {best_val_f1:.4f}")

    # ── Save ───────────────────────────────────────────────────────────────
    torch.save({
        "model_state_dict": model.state_dict(),
        "model_config":     cfg,
    }, models_dir / MODEL_FILE)

    saved_params = {
        "alpha":         alpha,
        "temperature":   temperature,
        "lr":            lr,
        "epochs":        epochs,
        "batch_size":    batch_size,
        "best_val_f1":   best_val_f1,
        "seed":          seed,
        "base_model":    "bilstm.pt",
    }
    with open(models_dir / PARAMS_FILE, "w") as f:
        json.dump(saved_params, f, indent=2)

    logger.info("SimCSE BiLSTM saved to %s", models_dir / MODEL_FILE)
    return saved_params


# ── Inference ──────────────────────────────────────────────────────────────

def load_model(
    models_dir: str | Path,
    device_str: str = "auto",
) -> tuple[BiLSTMClassifier, Any, torch.device]:
    """Returns (model, tokenizer, device) — identical interface to bilstm.py."""
    models_dir = Path(models_dir)
    device     = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
        if device_str == "auto" else device_str
    )
    checkpoint = torch.load(models_dir / MODEL_FILE,
                            map_location=device, weights_only=True)
    model = BiLSTMClassifier(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer_path = models_dir / "bilstm_tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path) if tokenizer_path.exists() else TOKENIZER_ID
    )
    return model, tokenizer, device


def predict_proba(
    texts:      list[str],
    models_dir: str | Path,
) -> np.ndarray:
    """Returns class probabilities (n, 3) — used by Layer 4 fusion."""
    model, tokenizer, device = load_model(models_dir)
    ds  = SimCSEDataset(np.array(texts), np.zeros(len(texts), dtype=np.int64), tokenizer)
    ldr = DataLoader(ds, batch_size=256, shuffle=False)
    all_probs = []
    with torch.no_grad():
        for batch in ldr:
            logits = model(batch["input_ids"].to(device),
                           batch["attention_mask"].to(device))
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(all_probs)