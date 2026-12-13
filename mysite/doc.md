Providence Tower v2 is a retrieval-augmented generation system for the Ys game series. It's two things in one repo: an offline pipeline that turns the entire Ys wiki into a vector corpus, and a LangGraph service that answers questions over it. The corpus is fixed at ingest time — no wiki is fetched at request time — and answers come from a one-way Planner → Fetcher → Thinker graph. A FastAPI app (deployed to Cloud Run) and a bundled chat page sit on top.

## The problem
The predecessor routed by semantic search and fetched wiki pages on demand. That worked for single pages but failed at cross-document questions and "finding a needle in a haystack" — the fetch step couldn't reliably assemble facts scattered across pages. v2 answers that by pre-fetching every page (~1768) once, so retrieval always runs against a complete local corpus.

## Shape of the system
- **Ingestion** — pulls every Ys wiki page as HTML and converts it to clean markdown.
- **Chunking** — splits markdown into 500–1000 char chunks, each carrying a breadcrumb and metadata.
- **Embedding** — vectorizes chunks locally with BGE-small-en-v1.5 and seeds them into a vector store.
- **RAG graph** — a one-flow LangGraph: Planner → Fetcher → Thinker → Context.
- **Serving** — FastAPI service plus a bundled static chat UI; Redis holds vectors, session history, the Thinker cache, and rate-limit counters.
- Flow: wiki API → markdown → chunks → embeddings → vector store; query → Planner → Fetcher (hybrid search + rerank) → Thinker → answer.

## Key decisions
- **Pre-fetch the whole wiki** instead of fetch-on-demand: trades storage and freshness for cross-document retrieval and speed.
- **One-flow graph, no backward edges**: retry loops added latency that hurt conversational clarity, so conversation history replaces the retry path.
- **BGE-small-en-v1.5 over all-MiniLM-L6-v2**: better entity disambiguation for niche game lore, at the cost of slow local embedding — which is why corpus embedding runs on Colab.
- **Split runtime**: corpus vectors are embedded locally; RAG-time query embedding and reranking call Cloudflare Workers AI, keeping PyTorch out of the API image and avoiding per-chunk OpenAI embedding cost.

## Boundaries
- Corpus is Ys-only and static: no live wiki fetch or automatic re-embedding at request time.
- Query embedding and reranking require Cloudflare Workers AI; there is no local fallback.
- The public deployment is rate-limited and treated as a portfolio app.

## Stack
Python 3.11 / FastAPI / LangGraph · Redis Stack or Upstash Vector · BGE-small-en-v1.5 (local + Cloudflare) · OpenAI GPT (Planner/Thinker) · Cloudflare Workers AI reranker · Google Cloud Run

## Going deeper
README and per-module docs: https://github.com/rkvilena/providence-tower/blob/main/README.md
Architecture notes: https://github.com/rkvilena/providence-tower/blob/main/docs/rag.md
