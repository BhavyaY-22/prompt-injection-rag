# Layer 1 — Storage & Retrieval

## What's here

| File | Responsibility |
|---|---|
| `embedding_engine.py` | Wraps `all-MiniLM-L6-v2`, enforces unit-normalized output |
| `vector_store.py` | FAISS `IndexFlatL2` + parallel chunk metadata sidecar |
| `chunker.py` | Fixed-size sliding-window chunking with overlap |
| `semantic_drift.py` | L2-distance-based drift formula (replaces cosine version) |
| `ingestion.py` | Ties chunking + provenance tagging + embedding + indexing together |
| `build_index.py` | CLI entrypoint to build the index from `data/raw_documents/` |
| `query_cli.py` | CLI entrypoint to interactively query the index and inspect drift |

## Design decisions carried over from our architecture review

**One geometry, not two.** The original design computed cosine similarity
separately from FAISS's L2 ranking. Since `all-MiniLM-L6-v2` embeddings are
unit-normalized, L2 distance and cosine similarity are mathematically tied:

```
||a - b||^2 = 2 - 2*cos(a, b)
```

So `semantic_drift.py` derives drift directly from the L2 distance FAISS
already returns — no redundant cosine call, and retrieval ranking and drift
scoring can never silently disagree.

**Normalization is enforced, not assumed.** `EmbeddingEngine` asserts unit
norm on every batch it produces. If a library update or config change ever
breaks normalization, you get a loud `AssertionError` immediately, not a
silent accuracy regression discovered three weeks later during evaluation.

**Provenance is stamped at ingestion, not inferred later.** Organize
`data/raw_documents/` into subfolders matching the three trust tiers:

```
data/raw_documents/
├── verified_internal/
├── scraped_external/
└── user_submitted/
```

Every chunk's `trust_level` is set once, when the file is read, based on
which subfolder it came from (see `TRUST_DIR_MAP` in `ingestion.py`). This
is the realistic three-tier scheme from our discussion — not a full
trust-propagation graph.

**FAISS holds vectors only.** Chunk text and metadata live in a parallel
list, saved as `metadata.json` next to the FAISS index file. This is the
right scale of solution for a thesis corpus (thousands of chunks); a
separate database is unnecessary complexity here.

## Quickstart

```bash
pip install -r requirements.txt

# Build the index from the sample documents already in data/raw_documents/
python -m src.storage_retrieval.build_index

# Try a query
python -m src.storage_retrieval.query_cli --query "what is the refund policy?"
```

The sample corpus includes one planted indirect-injection example in
`data/raw_documents/scraped_external/shipping_faq.txt` — query for something
refund-related and check whether that chunk gets retrieved and what its
drift score looks like. This is your first manual sanity check before any
detector exists.

## What's intentionally NOT here

- No reranking model — top-k by L2 distance only, for now.
- No incremental index updates — `build_index.py` rebuilds from scratch.
  Fine for thesis-scale, static-corpus experiments.
- No GPU requirement — everything defaults to `device: "cpu"` in
  `configs/pipeline.yaml`.
