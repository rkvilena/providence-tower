# Embedding Module Documentation

## Overview

The corpus pipeline is `ingest → chunk → embed → seed`. Embedding turns chunked
markdown into vectors and writes **artifacts** (JSONL parts plus a `manifest.json`);
`seed_embeddings.py` is the only writer into the vector store and reconciles the
store against those artifacts.

Compute (CPU vs GPU) and store (local Redis Stack vs Upstash) are environment
choices, not separate pipelines. Corpus vectors are produced with the local BGE
model; only RAG-time query embedding and reranking run on Cloudflare Workers AI.

## Module Structure

- `embed.py` — artifact-only exporter (JSONL parts + `manifest.json`)
- `embedding_service.py` — core local BGE embedding logic
- `lineage.py` — single source of truth for the embedded text and its `content_hash`
- `schema.py` — lightweight `ChunkDocument` model (no PyTorch imports)
- `seed_embeddings.py` — the only store writer: content-hash reconcile
- `ptv2_embed.ipynb` — thin Colab shell that runs `embed.py` (no pipeline logic)

Local model dependencies live in `core/requirements-embedding.txt` (the portable CPU
default). `core/requirements-embedding-gpu.txt` layers the CUDA torch build on top for
GPU hosts.

## Process Flow

### 1. Embed → artifacts

```bash
python core/embedding/embed.py \
  --input-dir data/chunked_md \
  --output-dir data/embed_artifacts \
  --device cpu
```

- Writes sequential `part_00001.jsonl` files (at most `--write-part-size` rows each)
  plus a `manifest.json`, clearing any stale parts first.
- Every row carries `content_hash`: the SHA-256 of the exact embedded text
  (breadcrumb prefix + body). This is the reconcile fingerprint.
- The manifest records lineage: model, `vector_dim`, `device`, input/output dirs,
  `chunker` and `chunker_config` (read from `chunk_manifest.json`), `source_commit`,
  `created_at`, and the document/part counts.
- `--device cpu|cuda` selects the torch device (see [GPU](#gpu) below).

### 2. Seed → reconcile

```bash
python core/embedding/seed_embeddings.py \
  --export-dir data/embed_artifacts \
  --index-name rag_chunks_idx \
  --key-prefix rag:chunk:
```

The seeder:

1. **Gates on completeness** before touching the store — the manifest must parse,
   carry a valid `vector_dim`, and list existing parts whose row counts match the
   manifest and sum to `written_rows`.
2. **Verifies the index dimension** — a mismatch fails loudly and nothing is written.
3. **Reconciles**: upserts rows that are new or whose stored `content_hash` differs
   (an absent/`None` stored hash counts as changed), and deletes orphans — store ids
   absent from the artifact set — discovered via enumeration.
4. **Scopes by `--key-prefix`** so enumeration only sees this index's keys; give each
   index or experiment its own prefix.
5. **Never deletes under `--resume-from`** — that path resumes a partial run, so the
   artifact set is incomplete and deletion is skipped with a warning.

An identical re-run is a zero-write no-op.

## GPU

`--device cpu|cuda` selects the torch device. On a CUDA host install the GPU override:

```bash
uv pip install -r core/requirements-embedding-gpu.txt pytest
```

`core/requirements-embedding.txt` stays the portable CPU-only default.

## Colab

`ptv2_embed.ipynb` is a **thin** shell: it installs `sentence-transformers`, mounts
Drive, and runs `core/embedding/embed.py` to export artifacts. No pipeline logic
lives in the notebook.

## Model

- `BAAI/bge-small-en-v1.5` (384 dims) — the current corpus model.

## RAG Integration

Corpus vectors are consumed by semantic search with metadata filtering using
384-dimensional vectors. At request time the Fetcher embeds each query through
Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` (`mean` pooling) and reranks
through `@cf/baai/bge-reranker-base`; see [rag.md](rag.md).

Before relying on the mixed-provider path, run the manual compatibility smoke check
with Cloudflare credentials configured:

```bash
python -m test.manual_bge_compatibility
```

It compares local and Cloudflare vectors for one fixed sample and confirms both are
384-dimensional and directionally compatible. It is a compatibility check, not a
model-quality benchmark.
