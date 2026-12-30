# Command Reference

Canonical list of runnable commands for Providence Tower v2. Run every command from the repository root (Git Bash on Windows). Module docs and the test guide link here for the full command list and note their own preconditions.

Preconditions used below:

- **Redis Stack / Upstash** — a reachable vector store configured in `core/.env`.
- **`.env`** — `core/.env` copied from `core/example.env` and filled in (`OPENAI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_AUTH_TOKEN`, Redis settings).
- **Cloudflare credentials** — `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_AUTH_TOKEN` with Workers AI permission; required for all RAG-time query embedding and reranking.
- **Embedding extra** — `uv run --extra embedding-cpu` or `--extra embedding-gpu`; required for the local embedding stack, including the `rcts` chunker and the manual BGE check. Extras are mutually exclusive, and plain `uv run` re-syncs to the default environment and prunes torch.

## Setup

Plain `uv sync` installs the default API/runtime dependencies (no PyTorch or SentenceTransformers). Install one embedding extra when you need local corpus embedding.

```bash
# Default environment (API/runtime; also installs the dev group: pytest, ruff)
uv sync

# Optional local embedding stack (CPU)
uv sync --extra embedding-cpu

# Optional local embedding stack (GPU / CUDA 12.1)
uv sync --extra embedding-gpu
```

Create the local environment file (never commit it) and fill in the values:

```bash
cp core/example.env core/.env
```

Run Redis Stack with vector search locally (alternative: set `VECTOR_STORE_PROVIDER=upstash` and the Upstash values in `core/.env`):

```bash
docker run -d --name redis-stack -p 6379:6379 -p 8001:8001 redis/redis-stack:latest
```

## Run

Interactive CLI (needs `.env`, Redis or Upstash, and a seeded vector store):

```bash
uv run python main.py
```

API development server on `http://localhost:8000` with reload (needs `.env`; RAG requests need the vector store and Cloudflare credentials):

```bash
uv run python -m core.main
```

The production Docker image starts the same app with:

```bash
uvicorn core.main:app --host 0.0.0.0 --port 8080
```

## Corpus pipeline

The corpus path is `ingest → chunk → embed → seed` and is manual. It does not need the API server.

### 1. Ingest wiki pages

Writes raw markdown files named `<page_id>__<slug>.md` plus `manifest.json` into the output directory. Needs network access to the MediaWiki API; no Redis or credentials required.

```bash
uv run python -m core.ingestion.ingest \
  --api-url https://yswiki.com/api.php \
  --output-dir ./data/raw_markdown \
  --namespace 0
```

Add `--limit N` for a small test run, or `--title "Page title"` for a single page.

### 2. Chunk markdown

Default `markdown` chunker (no extra dependencies):

```bash
uv run python -m core.chunking.chunk all \
  --input-dir ./data/raw_markdown \
  --output-dir ./data/chunked_md \
  --min-chars 500 \
  --max-chars 1000 \
  --overlap-ratio 0.1
```

Single file:

```bash
uv run python -m core.chunking.chunk one "123__Adol_Christin.md" \
  --input-dir ./data/raw_markdown \
  --output-dir ./data/chunked_md
```

The `rcts` chunker uses `langchain-text-splitters`, so run it with an embedding extra (requires `embedding-cpu` or `embedding-gpu`):

```bash
uv run --extra embedding-cpu python -m core.chunking.chunk all \
  --input-dir ./data/raw_markdown \
  --output-dir ./data/chunked_md \
  --chunker rcts
```

### 3. Export embeddings

Runs the local BGE model and writes JSONL parts plus `manifest.json`; it never writes the vector store. Requires an embedding extra.

```bash
uv run --extra embedding-cpu python core/embedding/embed.py \
  --input-dir ./data/chunked_md \
  --output-dir ./data/embed_artifacts \
  --device cpu
```

On a CUDA host use the GPU extra:

```bash
uv run --extra embedding-gpu python core/embedding/embed.py \
  --input-dir ./data/chunked_md \
  --output-dir ./data/embed_artifacts \
  --device cuda
```

### 4. Seed embeddings

Reconciles the exported artifacts into the configured vector store (upserts new/changed rows, deletes orphans). Requires Redis Stack or Upstash configured in `core/.env`. Flags: `--export-dir`, `--index-name`, `--key-prefix`, `--write-batch-size`, `--resume-from N` (resume skips parts below N and disables orphan deletion).

```bash
uv run python -m core.embedding.seed_embeddings \
  --export-dir ./data/embed_artifacts \
  --index-name rag_chunks_idx \
  --key-prefix rag:chunk:
```

The script path form works too:

```bash
uv run python core/embedding/seed_embeddings.py \
  --export-dir ./data/embed_artifacts \
  --index-name rag_chunks_idx \
  --key-prefix rag:chunk:
```

## RAG phases

Run the full flow or a single phase. Needs `.env`, a seeded vector store (Redis Stack or Upstash), and Cloudflare credentials; the planner/thinker also use `OPENAI_API_KEY`.

```bash
# Full RAG flow
uv run python -m core.rag.rag --full-flow --query "Ys VIII combat system"

# Individual phases
uv run python -m core.rag.rag --phase planner --query "Character abilities"
uv run python -m core.rag.rag --phase fetcher --file planner_output.json
uv run python -m core.rag.rag --phase thinker --file fetcher_output.json
```

Optional flags include `--session-id`, `--chat-history-json`, and `--output-dir` (default `data/rag_result`).

## Tests and checks

### Fast unit tests and component checks

Unit tests use fakes and need no credentials or live services. The `embedding-cpu` extra covers the local embedding tests:

```bash
uv run --extra embedding-cpu pytest test/unit -q
```

SSE endpoint check without pytest, Redis, or model access:

```bash
uv run python -m core.test.test_sse_stream
```

Manual local-vs-Cloudflare BGE compatibility check (needs the embedding extra and Cloudflare credentials):

```bash
uv run --extra embedding-cpu python -m test.manual_bge_compatibility
```

### Golden dataset

Regenerate `test/GOLDEN-DATASET.jsonl` from `test/GOLDEN-DATASET.json` with the golden-dataset sync script (`test.sync_golden_dataset.py`; edit only the JSON source), and verify it without rewriting:

```bash
uv run python test/sync_golden_dataset.py
uv run python test/sync_golden_dataset.py --check
```

### Benchmark harness

The benchmark needs a reachable vector store with the golden dataset's expected chunk IDs, `core/.env`, and `OPENAI_API_KEY` plus Cloudflare credentials for live RAG calls.

Preflight only (checks every expected chunk ID exists in the configured store):

```bash
uv run python -m test.benchmark_preflight
```

One-command benchmark (runs the dataset `--check` first, then the runner and evaluator):

```bash
uv run python -m test.run_benchmark
```

Runner flags: `--run-id`, `--ids`, `--limit` (mutually exclusive with `--ids`), `--warmup`, `--output-dir`. For example:

```bash
uv run python -m test.run_benchmark --run-id smoke --ids 1,10,12 --warmup
uv run python -m test.run_benchmark --limit 5 --output-dir test/results/first-five
```

Standalone stages (from saved run results or the live service as noted):

```bash
# Run the benchmark directly
uv run python -m test.benchmark_runner --run-id baseline

# Evaluate saved answers (local files only)
uv run python -m test.benchmark_evaluator --run-dir test/results/baseline

# Regenerate report.md (local files only)
uv run python -m test.benchmark_report --run-dir test/results/baseline

# Compare two saved runs (local files only; add --per-question for details)
uv run python -m test.benchmark_compare --baseline test/results/baseline --candidate test/results/candidate
```

## RAG simulation (load baseline)

Local load-test baseline for the real `/rag/chat` pipeline and Redis Stack, with the remote model providers replaced by a local HTTP mock. Normal runs need **no provider credentials** and make **no external model calls**. Prerequisites: a running Docker daemon and `k6` on `PATH`.

```bash
uv run python simulation/run_simulation.py
```

Flags: `--run-id`, `--vus`, `--duration`, `--results-dir` (default `data/simulation_results/<run-id>`), `--delay-profile`, and `--keep`. The entrypoint builds/starts the Compose stack, waits for Redis, seeds the fixture corpus, waits for API/mock readiness, runs the k6 baseline scenario, captures artifacts (`summary.json`, `report.md`, `inference-mock-stats.json`, `run.json`), and tears the stack down with its volumes on success, failure, or interruption unless `--keep` is set.

Opt-in live-provider latency calibration for the mock delay profile (requires real provider credentials, low volume: default 3 queries, cap of 5, default output `data/simulation_results/delay_profile.json`):

```bash
uv run python simulation/calibrate.py --queries 3 --repeats 1 --output data/simulation_results/delay_profile.json
```

## Formatting

Lints and formats Python code with ruff (installed with the dev group). The lint rule set and target version are configured in `pyproject.toml`.

```bash
bash format.sh
uv run ruff check .
uv run ruff format .
uv run ruff format --check .
```
