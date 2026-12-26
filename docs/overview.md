# Providence Tower v2 — Overview

## Problem and approach

Providence Tower v2 is a Retrieval-Augmented Generation system specialized for Ys game series knowledge, built with a LangGraph architecture.

Based on my previous work in Providence Tower Prototype, which utilized page routing for semantic search and fetched pages directly from MediaWiki for information processing, I found that the prototype had a fatal flaw. The "best" state graph I could come up with couldn't handle cross-document processing properly and was bad at "finding a needle in a haystack". Semantic search usage comes with the expectation of fetching and processing the relevant information, which left me pretty dissatisfied. Hence, I rethought my approach to fetch the entire Ys wiki first for quicker and more precise search.

The corpus pipeline is **ingest → chunk → embed → seed → RAG**.

## Ingest

[Ingestion](ingestion.md) is the first important step to actually put all Ys data from the MediaWiki API into our system. I decided to fetch every page the Ys Wiki has (about 1768 pages) in HTML form and use a special parser to create its markdown version. Markdown provides the clear hierarchy the page has, which in my hypothesis helps a lot in our RAG system.

## Chunk

[Chunking](chunking.md) basically splits every markdown file into chunks of about 500–1000 characters. This part had a problem initially, since many chunks had "useless" context but held crucial terms (for example a character page hyperlink with no other information). Basically now the chunk contains the actual information and its metadata, which is very useful for the semantic search process.

## Embed and seed

[Embedding](embedding.md) converts the chunks into vectors, exported as artifacts and then reconciled into the vector store (Redis Stack or Upstash Vector). Configuration of index and hash for the chunks makes Redis, which already serves its data from RAM, ideal to achieve speed while also being capable of semantic search. I solved the problem mentioned in the chunking step by not processing chunk text with length below 60 characters. It's a bit of a "greedy" method, but I think it's logical: a lot of crucial information can't be conveyed within that limit.

Regarding the embedding itself, I tried to avoid `text-embedding-3-small` usage as it could cost a lot for more than 10000 chunks. I found the `sentence_transformers` library, which provides the means to transform text into vectors locally while also being free and lightweight. But I did find a fatal flaw, as the test results never managed to return precise information properly. Turns out changing to `bge-small-en-v1.5` from `all-MiniLM-L6-v2` already made things better, with test results starting to show relevant chunks. The downside of the change though: processing locally without a GPU becomes very slow. An idea came to utilize free Jupyter notebook processing from Google Colab, which I use to embed every chunk and pack them into a collection of JSONL files. A seeder from those artifacts into the vector store is now part of the pipeline via `core/embedding/seed_embeddings.py`, and it is worth a lot compared to waiting for a long time.

```markdown
`all-MiniLM-L6-v2` has a characteristic to be able to identify which is "person", which is "item" and so on, but somehow it said that it can't differentiate between "Daniel" and "Kent", which are 2 different persons; hence having a specific entity in the query didn't guarantee an accurate fetch result.

`bge-small-en-v1.5` performs better because it is said to be a niche/specific retriever specialist. Storage-wise it is larger, but not much (~133 MB vs ~90 MB), and it has the same vector dimension (384) but larger parameter count (33M vs 22M) and sequence length (512 tokens vs 256 tokens). Indeed, a test proved the claim of it as a niche/specific specialist.
```

## RAG

Then we have [RAG](rag.md), the core system of this project, implemented using LangGraph for agent orchestration.

The final structure went through 1 revision and 1 improvement. Previously, I wanted to utilize LangGraph capabilities to move around based on specific state between nodes so I could retry fetching from the vector store with different queries, hoping the Thinker node would finally form an answer. But then I thought that this conversational style of system needs good clarity for the user, which usually a long time of processing didn't offer. Based on that, I simplified the structure with a "one-flow" principle: never looking back between nodes.

![RAG State Graph](rag_stategraph.png)

At some point during development, I remembered that we can use conversation history as context, which serves the same purpose as "retry fetch". Until this point, context should not be a problem, except that the results still did not satisfy me: too much irrelevant information or straight-up wrong facts.

The best improvement for this problem comes from the Planning node improvement. I emphasize the need to extract meaningful entities from the user query in the Planning agent prompt and include hybrid search in the Fetcher node. These 2 improvements changed response quality since the first time. I think entity-based search helps limit the scope a lot.

## API

The system is served through a FastAPI app with a bundled static chat UI. It exposes a blocking `POST /rag/chat` endpoint and a streaming `POST /rag/chat/stream` (SSE) endpoint that reports phase progress and forwards Thinker output deltas before the final answer. To keep latency down, the Thinker adds a Redis response cache, routes short high-confidence questions to a lighter model, and skips the LLM entirely when retrieval is too weak. See [rag.md](rag.md) for the details, and [commands.md](commands.md) for how to start the API server or the interactive CLI.

Detailed implementation documentation lives in the module docs: [ingestion.md](ingestion.md), [chunking.md](chunking.md), [embedding.md](embedding.md), and [rag.md](rag.md). The [command reference](commands.md) lists every runnable command; the [C4 model snapshot](c4/README.md) describes the architecture.

## Tech Stack

- **Framework**: LangGraph
- **Embeddings**: BGE-small-en-v1.5 (local corpus preparation; Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` for RAG query embeddings)
- **Vector Store**: Redis Stack or Upstash Vector
- **LLM**: OpenAI GPT (Planner/Thinker)
- **Reranking**: Cloudflare Workers AI `@cf/baai/bge-reranker-base`
- **Language**: Python 3.11+

## Configuration

Key environment variables in `core/.env` (copied from `core/example.env`):

- `OPENAI_API_KEY`: OpenAI API key for LLM components
- `CLOUDFLARE_ACCOUNT_ID`: Cloudflare account that owns the Workers AI models
- `CLOUDFLARE_AUTH_TOKEN`: Workers AI API token (in Cloud Run: GCP Secret Manager secret `providence-cloudflare-auth-token`)
- `REDIS_HOST`, `REDIS_PORT`: Redis connection details
- `PLANNER_AGENT` / `PLANNER_MODE`: Enable/disable or choose LLM-based query planning
- `RERANK_ENABLED`: Toggle Cloudflare reranking
- `RAG_HISTORY_WINDOW`: Conversation history length
- `VECTOR_STORE_PROVIDER`, `UPSTASH_VECTOR_URL`, `UPSTASH_VECTOR_TOKEN`, `UPSTASH_REDIS_URL`: vector-store/history backend

Only RAG-time query embedding and reranking are cloud-backed. Corpus preparation (`core/embedding/embed.py`, `ptv2_embed.ipynb`) and manual vector seeding stay local; see [embedding.md](embedding.md) and [commands.md](commands.md).

## Monitoring

- Latency metrics tracked per node
- Session history in Redis
- Result files in `data/rag_result/`
