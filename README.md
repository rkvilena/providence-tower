# Providence Tower v2 — Ys Series RAG System

![Providence Tower v2](docs/Ys_Logo.webp)

Providence Tower v2 is a Retrieval-Augmented Generation system specialized for Ys game series knowledge, built on a LangGraph pipeline (Planner → Fetcher → Thinker → Context) over a locally embedded MediaWiki corpus and served through a FastAPI app with a bundled chat UI.

## Documentation

- [Overview](docs/overview.md) — problem, approach, and the ingest → chunk → embed → seed → RAG story
- [Command reference](docs/commands.md) — canonical setup, run, corpus, RAG, test, and formatting commands
- [C4 model snapshot](docs/c4/README.md) — context, container, and component views
- Module docs:
  - [Ingestion](docs/ingestion.md)
  - [Chunking](docs/chunking.md)
  - [Embedding](docs/embedding.md)
  - [RAG](docs/rag.md)
- [Test guide](test/README.md) — unit tests, golden benchmark, and evaluation

## Quick start

Prerequisites: Python 3.11+, uv 0.14.0 (tested), Redis Stack or Upstash Vector, an OpenAI API key, and a Cloudflare account ID plus Workers AI API token (RAG query embeddings and reranking run in the cloud).

Setup, environment configuration (`core/example.env` → `core/.env`), Redis Stack via Docker, the corpus pipeline, running the CLI/API, tests, and formatting are all documented in the [command reference](docs/commands.md).

## Tech Stack

- **Framework**: LangGraph
- **Embeddings**: BGE-small-en-v1.5 (local corpus preparation; Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` for RAG query embeddings)
- **Vector Store**: Redis Stack or Upstash Vector
- **LLM**: OpenAI GPT (Planner/Thinker)
- **Reranking**: Cloudflare Workers AI `@cf/baai/bge-reranker-base`
- **Language**: Python 3.11+

## ⚠️ Disclaimer

This project utilizes content from the Ys Wiki (hosted on Fandom) for educational and research purposes in developing Retrieval-Augmented Generation systems. All intellectual property rights for the Ys series, including characters, lore, and game content, belong to **Nihon Falcom Corporation**.

**Content Credits:**
- Game content, characters, and lore: © Nihon Falcom Corporation
- Wiki content and community contributions: © Fandom and respective contributors

**DMCA Compliance:**
This project respects intellectual property rights. If you are a rights holder and believe content should be removed, please contact us at **<rkvilena11@gmail.com>** with:
- Identification of the copyrighted work
- Location of the allegedly infringing material
- Your contact information
- A statement of good faith belief

All legitimate DMCA requests will be promptly addressed by removing the specified content.
