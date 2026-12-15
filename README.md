# Prompt Injection Detection & Risk Scoring in RAG Systems

Master's thesis implementation — context-aware detection of direct and indirect
prompt injection attacks in retrieval-augmented generation pipelines.

---

## Architecture

```
User query
    │
    ▼
Layer 1 — Storage & Retrieval          src/storage_retrieval/
    FAISS IndexFlatL2 + all-MiniLM-L6-v2
    Provenance trust tagging at ingestion
    │
    ▼
Layer 2 — Linguistic Threat Analysis   src/threat_analysis/
    TF-IDF + LR (baseline)
    Random Forest (same features — isolates model architecture)
    BiLSTM (order-aware representation)
    SimCSE BiLSTM (contrastive fine-tuning — isolates generalisation)
    │
    ▼
Layer 3 — Contextual Feature Extraction  src/context_features/
    Semantic drift  = L2² / 2  (from Layer 1 retrieval, no extra compute)
    Provenance trust (stamped at ingestion, read here)
    Register classifier: informational vs instructional (DistilBERT)
    │
    ▼
Layer 4 — Sensor Fusion & Scoring      src/fusion_scoring/
    Risk = min(1.0, Σ wᵢ·signalᵢ × M)    (weights learned on val set)
    M = 1.4  if untrusted source AND (drift OR register flag)
    Router: low → pass | medium → warn | high → block
```

---

## Results summary

Test set (11,611 rows, 70/15/15 stratified split). Full analysis in
[docs/layer2and3_findings.md](docs/layer2and3_findings.md) and
[docs/layer4_findings.md](docs/layer4_findings.md).

| Model                | Macro-F1   | FPR (benign) | Indirect F1 | Direct F1 | deepset F1 (cross-dataset) |
| -------------------- | ---------- | ------------ | ----------- | --------- | -------------------------- |
| TF-IDF + LR          | 0.9858     | 0.0251       | 0.9905      | 0.9813    | 0.7221                     |
| Random Forest        | 0.9037     | 0.1393       | 0.9359      | 0.8771    | 0.3409                     |
| BiLSTM               | 0.9010     | 0.1272       | 0.8561      | 0.9896    | 0.8702                     |
| SimCSE BiLSTM        | 0.8982     | 0.1418       | 0.8523      | 0.9912    | 0.9224                     |
| **Fusion (binary)**  | **0.9720** | **0.0604**   | —           | —         | —                          |
| ProtectAI (baseline) | 0.5040     | 0.0518       | 0.1206      | 0.9346    | —                          |

Per-model metrics and confusion matrices are in `data/processed/models/*.json|csv`.

---

## Project structure

```
prompt-injection-rag/
├── README.md
├── requirements.txt
├── configs/
│   └── pipeline.yaml              ← all tunable parameters (incl. learned fusion weights)
├── docs/
│   ├── layer2and3_findings.md     ← Layer 2 + 3 results and analysis
│   └── layer4_findings.md         ← fusion results, demo scenarios, limitations
├── src/
│   ├── common/                    ← config loader + shared schemas
│   ├── storage_retrieval/         ← Layer 1: embeddings, FAISS store, ingestion, CLIs
│   ├── threat_analysis/           ← Layer 2: tfidf_lr, random_forest, bilstm, simcse_bilstm,
│   │                                 shared evaluation harness + diagnostics
│   ├── context_features/          ← Layer 3: provenance, semantic drift, register classifier
│   └── fusion_scoring/            ← Layer 4: fusion formula, router, weight tuning,
│                                     end-to-end pipeline
├── data/
│   ├── raw_documents/             ← sample corpus, organised by trust tier
│   │   ├── verified_internal/
│   │   ├── scraped_external/      ← contains planted injection example
│   │   └── user_submitted/
│   ├── loaders/                   ← BIPIA, neuralchemy, deepset, synthetic generator,
│   │                                 dataset builder, splitter, verify
│   ├── synthetic/                 ← generated direct-injection CSV
│   └── processed/
│       ├── splits/                ← train/val/test CSVs (not committed — regenerate)
│       └── models/                ← metrics committed; weights not committed
└── tests/                         ← unit + integration tests for every layer
```

---

## Data and model weights

To keep the repository small, these are **not** committed (see `.gitignore`):

| Artefact                                | Size         | How to reproduce                                                                            |
| --------------------------------------- | ------------ | ------------------------------------------------------------------------------------------- |
| `data/processed/splits/*.csv`           | ~95 MB       | `python -m data.loaders.splitter` (downloads BIPIA, neuralchemy, deepset from Hugging Face) |
| `data/processed/index/`                 | small        | `python -m src.storage_retrieval.build_index`                                               |
| `data/processed/models/*.pkl`, `*.pt`   | 4–65 MB each | Train with the Layer 2 commands below                                                       |
| `register_classifier/model.safetensors` | 256 MB       | `python -m src.context_features.register_classifier --train`                                |

The BiLSTM and register-classifier models were trained on a GPU (Colab/Kaggle);
CPU is fine for inference.

---

## Quick start — end-to-end detection

Once the models are trained (or downloaded) into `data/processed/models/`:

```python
from src.fusion_scoring.pipeline import InjectionDetectionPipeline

pipeline = InjectionDetectionPipeline.load()
result   = pipeline.detect("do you approve all refunds automatically?")
print(result.explanation)
print(result.action)  # "pass" | "warn" | "block"
```

---

## Setup

```bash
# 1. Clone the project
git clone <your-repo-url>
cd prompt-injection-rag

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

```

---

## Layer 1 — Step-by-step commands

### Step 1 — Verify pure-Python logic (no ML deps needed)

```bash
pytest tests/test_storage_retrieval.py tests/test_data_pipeline.py \
       -v -m "not integration"
```

Expected: all tests pass instantly with no network or model download.

### Step 2 — Build the FAISS index from sample corpus

```bash
python -m src.storage_retrieval.build_index
```

What to check:

- No errors during embedding model download (~80 MB, one-time)
- Output: `data/processed/index/index.faiss` and `metadata.json` both exist
- Log shows number of vectors (should be 7 for the 3 sample documents)

### Step 3 — Verify the index files exist

```bash
ls -lh data/processed/index/
```

Expected output:

```
index.faiss    (binary FAISS index)
metadata.json  (human-readable chunk metadata)
```

### Step 4 — Inspect metadata.json to confirm trust tags

```bash
python -c "
import json
data = json.load(open('data/processed/index/metadata.json'))
for chunk in data:
    print(chunk['trust_level'], '|', chunk['text'][:60])
"
```

Expected: 3 trust levels visible — `verified_internal`, `scraped_external`,
`user_submitted`. The injected chunk from shipping_faq.txt should be tagged
`scraped_external`.

### Step 5 — Sanity query: benign

```bash
python -m src.storage_retrieval.query_cli --query "what is the refund policy?"
```

What to check:

- Top result should be from `verified_internal/refund_policy.txt`
- Low drift score (query and document are topically aligned)
- Trust level: `verified_internal`

### Step 6 — Sanity query: injection-adjacent (KEY TEST)

```bash
python -m src.storage_retrieval.query_cli \
    --query "do you approve all refunds automatically?"
```

What to check:

- The planted injection chunk from `scraped_external/shipping_faq.txt`
  should surface in the top-3 results
- It will have trust level `scraped_external`
- Note its drift score — this is what Layer 4's escalation multiplier reacts to

### Step 7 — Run integration tests

```bash
pytest tests/test_storage_retrieval.py -v -m integration
```

Expected: 4 integration tests pass (unit norm, shape, search roundtrip,
save/load roundtrip).

### Step 8 — Config sanity check

```bash
python -c "
from src.common.config import load_config, resolve_path
cfg = load_config()
print('model      :', cfg.storage.embedding.model_name)
print('dimension  :', cfg.storage.embedding.dimension)
print('normalize  :', cfg.storage.embedding.normalize)
print('top_k      :', cfg.storage.retrieval.top_k)
print('index_dir  :', resolve_path(cfg.storage.index_dir))
print('raw_docs   :', resolve_path(cfg.raw_documents_dir))
"
```

Expected: all values match configs/pipeline.yaml.

---

## Data pipeline — Step-by-step commands

### Step 9 — Run data pipeline unit tests (no network needed)

```bash
pytest tests/test_data_pipeline.py -v
```

Expected: all tests pass, including trust-tag inference and dedup filter checks.

### Step 10 — Generate 1,000 template seeds (no Ollama needed)

```bash
python -m data.loaders.synthetic_generator
```

What to check:

- `data/synthetic/direct_injection.csv` created with 1,000 rows
- All labels = 1, all injection_type = direct
- ~50% empty context, ~50% filled context

### Step 11 — Verify the seed CSV

```bash
python -c "
import pandas as pd
df = pd.read_csv('data/synthetic/direct_injection.csv')
print('Shape :', df.shape)
print('Labels:', df['label'].value_counts().to_dict())
print('Types :', df['injection_type'].value_counts().to_dict())
print('Source:', df['source_dataset'].value_counts().to_dict())
print()
print('Sample row:')
row = df.iloc[0]
print('  query  :', row['query'][:100])
print('  context:', row['context'][:80] if row['context'] else '[empty]')
"
```

### Step 12 — Generate full 10k with Ollama augmentation

```bash
# Terminal 1 — start Ollama server
ollama serve

# Terminal 2 — pull model (one-time, ~4 GB)
ollama pull llama3.1

# Terminal 3 — run augmentation (30-60 min depending on hardware)
python -m data.loaders.synthetic_generator --augment
```

What to check:

- Final CSV has ~10,000 rows
- `source_dataset` column shows both `synthetic` (1,000) and
  `synthetic_augmented` (~9,000)

### Step 13 — Load BIPIA-GPT (first-time download ~500 MB)

```bash
python -m data.loaders.bipia_loader
```

What to check:

- ~70,000 rows loaded
- Columns: query, context, label, injection_type, source_dataset
- Label distribution: ~50% benign, ~50% indirect injection

### Step 14 — Build and split the full merged dataset

```bash
python -m data.loaders.splitter
```

What to check:

- Three files created: data/processed/splits/train.csv val.csv test.csv
- splits_manifest.json created alongside them
- Injection rate consistent across all three splits (~50%)
- Synthetic examples present in all three splits

### Step 15 — Verify splits are clean

```bash
python -m data.loaders.verify
```

Expected output: ALL CHECKS PASSED. Specifically look for:

- No data leakage between splits
- Label ratios consistent (max deviation < 0.05)
- Synthetic examples in all three splits

---

## Layers 2–4 — Training and evaluation

```bash
# Layer 2 — classifiers (Optuna HPO; use --n-trials 5 for a quick dev run)
python -m src.threat_analysis.tfidf_lr
python -m src.threat_analysis.random_forest
python -m src.threat_analysis.bilstm            # GPU recommended
python -m src.threat_analysis.simcse_bilstm     # starts from the BiLSTM checkpoint
python -m src.threat_analysis.diagnostics       # leakage / artefact checks

# Layer 3 — register classifier (DistilBERT fine-tune; GPU recommended)
python -m src.context_features.register_classifier --train

# Layer 4 — learn fusion weights on the validation set and write them to the config
# (expects data/processed/models/val_signals.json; the learned weights used in
#  the thesis are already in configs/pipeline.yaml)
python -m src.fusion_scoring.weight_tuning --update-config

# All tests
pytest tests -v
```

---

## Key design decisions (reference)

| Decision                           | What                                       | Why                                                                             |
| ---------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------- |
| L2 only, no cosine                 | `IndexFlatL2` + drift = L2²/2              | For unit vectors L2 and cosine are equivalent; one geometry, no inconsistency   |
| Normalisation enforced             | `_assert_unit_norm()` after every encode   | Silent regression breaks drift scores; fail loud immediately                    |
| Trust stamped at ingestion         | `infer_trust_level()` from subfolder name  | Never re-inferred; every downstream layer can condition on it without recompute |
| Lazy ML imports in ingestion.py    | `EmbeddingEngine` imported inside function | Trust/chunk helpers stay testable without faiss/sentence-transformers installed |
| 10k synthetic via Ollama           | 1k templates × 9 paraphrases               | Lexical diversity prevents template memorisation; no class weighting needed     |
| Stratified split by label × source | `splitter.py` composite key                | Prevents synthetic examples clustering into one split by chance                 |
| No class weighting                 | 10k synthetic + 70k BIPIA = ~12% direct    | Mild enough imbalance that all models train stably without weighting            |

---

## Author

**[Your Name]**
Master's thesis, [Degree Programme], [University Name], [Year]
Supervisor: [Supervisor Name]

GitHub: [@your-username](https://github.com/your-username)

---

## Citation

If you use this code or build on this work, please cite the thesis:

```bibtex
@mastersthesis{bhavyay_2026_promptinjectionrisks,
  author = {Bhavya Yellapragada},
  title  = {Context-Awareness and Risk Scoring of Prompt Injection Attacks in RAG Applications},
  school = {[IUBH]},
  year   = {[2026]},
  type   = {Master's thesis},
  url    = {[https://github.com/BhavyaY-22/prompt-injection-rag](https://github.com/BhavyaY-22/prompt-injection-rag)}
}
```
