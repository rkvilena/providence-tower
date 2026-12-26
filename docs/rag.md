# RAG Module Documentation (LangGraph)

> Canonical command list: [commands.md](commands.md).

## Overview
The RAG module implements a LangGraph-based retrieval-augmented generation pipeline with four sequential nodes: Planner → Fetcher → Thinker → Context. This architecture enables intelligent query planning, semantic retrieval, and thoughtful response generation.

## Graph Flow
```
START → [Planner] → [Fetcher] → [Thinker] → [Context] → END
```

### Node Sequence:
1. **Planner**: Analyzes user query and chat history to generate optimized search queries
2. **Fetcher**: Executes semantic search using the configured vector store (`VectorStoreProtocol`: Redis Stack or Upstash Vector) with optional reranking
3. **Thinker**: Synthesizes retrieved content into coherent, well-reasoned responses
4. **Context**: Pass-through node; history persistence happens in the caller (`RagService` / CLI)

## Node Details - Algorithmic Explanation

### 1. Planner Node (`planner.py`)
**What it actually does:**

**Step-by-step thinking process:**
1. **Understand the conversation**: Looks at the last few chat messages to understand context
2. **Condense the question**: If you ask "What about his sword skills?" after talking about Adol, it understands "What are Adol Christin's sword skills?"
3. **Break it down**: Takes complex questions and creates simpler search queries
   - Input: "Tell me about Adol's abilities and weapons in Ys VIII"
   - Output queries: ["Adol Christin abilities", "Adol Christin weapons", "Ys VIII combat system"]
4. **Find key terms**: Identifies important names and concepts for better filtering
   - Extracts: ["Adol Christin", "Ys VIII", "abilities", "weapons"]
5. **Fallback mode**: If AI isn't available, uses simple keyword extraction instead

**Real example transformation:**
- User asks: "How does the combat work in the latest game?" 
- After seeing history about Ys series, it creates: ["Ys combat system", "latest Ys game mechanics", "real-time combat Ys"]

**Planner routing (`PLANNER_MODE`):**
The node chooses between a deterministic planner and the LLM planner:
- `manual`: always use `ManualPlanner` — collapse the query to a noun phrase and extract capitalized entities with a regex, no LLM call
- `llm`: always use `LlmPlanner`, falling back to the manual planner if the call fails
- `both` (default): run the local `classify_complexity` heuristic first and escalate to the LLM only when needed

`classify_complexity` escalates to the LLM for comparison markers ("compare", "vs"), multiple questions, multi-part requests, very long queries (>30 words), and — when history exists — follow-up markers ("what about", "the other"), ambiguous references ("he", "his", "it"), or short clarification replies like "Ys Origin". Everything else stays on the deterministic path, keeping latency and cost low for simple lookups.

### 2. Fetcher Node (`fetcher.py`)
**What it actually does:**

**Search process explained:**
1. **Convert to numbers**: Sends each search query to Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` (384 numbers, `mean` pooling)
2. **Find similar content**: Searches the vector store (`VectorStoreProtocol`: Redis Stack or Upstash Vector) for content chunks with similar number patterns
3. **Filter by topics**: Uses the key terms from Planner to focus on relevant sections
4. **Quality check**: Sends the query and candidates to Cloudflare `@cf/baai/bge-reranker-base` and keeps its ranking
5. **Remove duplicates**: Ensures you don't get the same information multiple times

**Scoring system:**
- 0.0 to 1.0 scale where higher numbers mean better matches
- Retrieval scores come from the vector store; reranked order comes from Cloudflare
- There is no local absolute-score threshold gate: a successful rerank call is used as-is

**Hybrid Search Approach:**
- **Vector Search**: Primary semantic matching using BGE-small-en-v1.5 embeddings
- **Keyword Filtering**: Secondary filtering based on Planner-extracted entities
- **Reranking**: Cloudflare BGE reranker, optional via `RERANK_ENABLED`
- **Why Hybrid**: Combines semantic understanding with keyword precision for niche content

### 3. Thinker Node (`thinker.py`)
**What it actually does:**

**Response building process:**
1. **Read everything**: Looks at all the retrieved information chunks
2. **Check if enough**: Decides if there's sufficient information to answer properly
3. **Weave together**: Combines information from different sources into one coherent answer
4. **Be honest**: If information is missing or conflicting, it acknowledges this
5. **Track sources**: Remembers which content chunks were used for the answer

**Decision making examples:**
- If finds 3 good chunks about Adol's abilities → "Yes, I can answer this"
- If only finds vague or unrelated chunks → "I don't have enough specific information"
- If information conflicts between sources → Presents different perspectives

**Fast paths (all optional, config-driven):**
- **Skip** (`THINKER_SKIP_ENABLED`): when retrieval is empty, or the top score is below `THINKER_SKIP_MIN_SCORE`, or retrieval is sparse and weakly reranked below `THINKER_SKIP_MAX_SCORE`, the LLM call is skipped and a deterministic clarifying answer is returned
- **Model routing** (`THINKER_FAST_ENABLED`): short, single-topic, high-confidence queries (`THINKER_FAST_MAX_QUERY_CHARS`, `THINKER_FAST_MAX_CHUNKS`, `THINKER_FAST_MIN_TOP_SCORE`) go to the lighter `THINKER_FAST_MODEL`
- **Response cache** (`THINKER_CACHE_ENABLED`): results are cached in Redis under a fingerprint of the query, condensed query, history, chunk IDs, model, prompt version, and context-budget config, so any input change naturally misses (`thinker_cache.py`)

**Context budgeting:**
Only the top `THINKER_MAX_CHUNKS` chunks are sent to the model. The first `THINKER_FULL_TEXT_CHUNKS` keep full text; the rest are truncated to `THINKER_MAX_CHUNK_CHARS`, then trimmed from the lowest-ranked chunk upward until the total fits `THINKER_CONTEXT_BUDGET`.

**Streaming:**
On the full-model path the Thinker streams raw JSON (`response_format={"type": "json_object"}`) and forwards fragments through the `on_delta` callback (surfaced as `answer_delta` SSE events); the accumulated JSON is validated into `ThinkerState` only after the stream ends. The fast-model path does not stream. `thinker_timing.ttft_ms` records time-to-first-token.

**References:**
When chunks are used, the node appends `References:` links built from each used chunk's `page_id` (`https://isu.fandom.com/wiki/?curid=<page_id>`), skipping that step when references are already present (for example, a cache hit).

**Fallback behavior:**
- When AI isn't available, uses simple scoring to decide if content is relevant
- Still provides basic answers but with less sophistication

### 4. Context Node (`context.py`)
The Context node is currently a **pass-through**: it returns the state unchanged. History persistence moved out of the graph and is handled by the caller — `RagService` for the API (`core/api/service.py`) and `rag.py` for the CLI.

**History persistence (handled outside the node):**
1. **Check response quality**: Only successful Q&A pairs (non-empty question and answer) are saved
2. **Persist to storage**: The turn is appended to Redis session history via `RedisHistoryStore`
3. **Reload updated history**: In-memory history is refreshed from the persisted data
4. **Maintain session integrity**: Storage failures are logged and never break the flow

**Session management features:**
- Automatic TTL (time-to-live) management for session data (`RAG_SESSION_TTL_SECONDS`)
- Windowed history that keeps only the most recent turns (`RAG_HISTORY_WINDOW`)
- Error resilience - continues operation even if Redis is temporarily unavailable
- Trace logging for debugging history persistence operations

## State Management (`schema.py`)

### Core State Classes:
- **RagState**: Main state container for the entire RAG flow (`session_id`, `user_query`, `phase`, `chat_history`, `history`, the node states, `thinker_timing`, `debug_trace`, `node_latencies_ms`, `created_at`)
- **PlannerState**: Query planning results (`condensed_query`, `planned_queries`, `entities`, `reasoning`, `source`)
- **FetcherState**: Retrieval results (`chunks`, `candidate_chunk_ids_by_query`, `query_timings`, `totals`)
- **ChunkHit**: A single retrieved chunk (`chunk_id`, `page_id`, `page_title`, `score`, `text`, `section`, `subsection`)
- **QueryFetchTiming** / **FetchTimingTotals**: Per-query and aggregate fetch timing/count breakdowns
- **ThinkerState**: Final response and sufficiency assessment (`sufficient`, `used_chunk_ids`, `response`)
- **ThinkerTiming**: Thinker instrumentation (`latency_ms`, token estimates, skip/cache/stream flags, `ttft_ms`, chunk score bounds)
- **HistoryTurn**: One persisted Q&A pair (`q`, `a`)

### State Flow:
```python
# Initial state
state = RagState(session_id="sess-123", user_query="query", history=[])

# After planner
state.planner_state = PlannerState(planned_queries=["query1", "query2"])

# After fetcher
state.fetcher_state = FetcherState(chunks=[chunk1, chunk2])

# After thinker
state.thinker_state = ThinkerState(response="final response")
```

## Usage Examples

### Full RAG Flow:
```python
from core.vector_store_factory import create_vector_store

graph = RagGraph(vector_store=create_vector_store())
state = RagState(
    session_id="sess-123", user_query="Tell me about Adol Christin's abilities"
)
result = graph.run(state)
print(result.thinker_state.response)
```

### Individual Node Execution:
```python
from core.vector_store_factory import create_vector_store

# Run just planner
planner = PlannerNode()
planned_state = planner.run(state)

# Run just fetcher
fetcher = FetcherNode(vector_store=create_vector_store())
retrieved_state = fetcher.run(planned_state)

# Run just thinker
thinker = ThinkerNode()
final_state = thinker.run(retrieved_state)
```

### CLI Usage:
```bash
# Full flow
uv run python -m core.rag.rag --full-flow --query "Ys series timeline"

# Individual phases
uv run python -m core.rag.rag --phase planner --query "Character abilities"
uv run python -m core.rag.rag --phase fetcher --file planner_output.json
uv run python -m core.rag.rag --phase thinker --file fetcher_output.json
```

## Integration Points

### With Embedding Module:
- Corpus vectors are produced locally with BGE-small-en-v1.5, exported as JSONL artifacts by `core/embedding/embed.py`, and reconciled into the store by `seed_embeddings.py`
- Query vectors use Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5`, kept in the same 384-dimensional space
- The reranker is Cloudflare `@cf/baai/bge-reranker-base`; run
  `uv run --extra embedding-cpu python -m test.manual_bge_compatibility` to
  recheck dimensional and directional compatibility
- Uses the vector-store protocol (local Redis Stack or Upstash) for semantic search and maintains chunk metadata for filtering

### With History Module:
- Chat history integration for query condensation
- Session-based conversation tracking
- Context preservation across turns

## Performance Features

- **Latency Tracking**: Each node records execution time in milliseconds
- **Warmup**: Tests Redis/Upstash connections on initialization
- **Fallback Systems**: A failed rerank call keeps vector-search order and is traced; query-embedding failures skip that query without local inference
- **Batch Processing**: One Cloudflare rerank request per non-empty query

## Configuration

Key settings in environment configuration:
- `PLANNER_AGENT`: Enable/disable LLM-based planning
- `PLANNER_MODE`: `manual` | `llm` | `both` (default) — planner routing
- `PLANNER_MODEL`, `PLANNER_MAX_QUERIES`, `PLANNER_PRESERVE_RICH_QUERY`: LLM planner model and output limits
- `RERANK_ENABLED`: Toggle Cloudflare reranking
- `RERANK_TOP_K`: Candidate count fetched before reranking
- `RAG_HISTORY_WINDOW`: Number of previous turns to consider
- `RAG_SESSION_TTL_SECONDS`: Session history TTL
- `THINKER_MODEL`, `THINKER_MAX_CHUNKS`, `THINKER_FULL_TEXT_CHUNKS`, `THINKER_MAX_CHUNK_CHARS`, `THINKER_CONTEXT_BUDGET`: Thinker model and context budgeting
- `THINKER_FAST_ENABLED`, `THINKER_FAST_MODEL`, `THINKER_FAST_MAX_QUERY_CHARS`, `THINKER_FAST_MAX_CHUNKS`, `THINKER_FAST_MIN_TOP_SCORE`: fast-model routing
- `THINKER_SKIP_ENABLED`, `THINKER_SKIP_MIN_SCORE`, `THINKER_SKIP_MAX_SCORE`: skip fast path
- `THINKER_CACHE_ENABLED`, `THINKER_CACHE_TTL_SECONDS`: Redis response cache
- `RATE_LIMIT_SHORT_*`, `RATE_LIMIT_LONG_*`: dual-window API rate limits
- `VECTOR_STORE_PROVIDER`, `UPSTASH_VECTOR_URL`, `UPSTASH_VECTOR_TOKEN`, `UPSTASH_REDIS_URL`: vector-store/history backend
- `CLOUDFLARE_ACCOUNT_ID`: Cloudflare account ID (regular environment variable)
- `CLOUDFLARE_AUTH_TOKEN`: Workers AI API token; required locally and at runtime

See `core/example.env` for the full set.

Model IDs are fixed in `core/inference/cloudflare_workers_ai.py`:
`@cf/baai/bge-small-en-v1.5` for query embeddings and
`@cf/baai/bge-reranker-base` for reranking.

### Credentials and deployment

- **Local**: put `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_AUTH_TOKEN` in
  `core/.env`. Local RAG requests call the same Cloudflare APIs as production.
- **Cloud Run**: the workflow passes `CLOUDFLARE_ACCOUNT_ID` as a normal
  environment variable and exposes `CLOUDFLARE_AUTH_TOKEN` from GCP Secret
  Manager secret `providence-cloudflare-auth-token`. The token is not duplicated
  in GitHub Actions secrets.
- **IAM**: the Cloud Run runtime service account must be able to read
  `providence-cloudflare-auth-token` (for example, Secret Manager Secret
  Accessor on that secret).
- **Cloudflare token scope**: the API token needs Workers AI permission for the
  account; the account also needs Workers AI enabled with its applicable
  usage/billing limits.

Only RAG-time query embedding and reranking are cloud-backed. The corpus path stays
local: `core/embedding/embed.py` writes artifact parts plus a `manifest.json`, and
`core/embedding/seed_embeddings.py` reconciles those artifacts into local Redis Stack
or Upstash. Both are manual steps described in [embedding.md](embedding.md).

### Manual acceptance

No repository deployment/IAM test exists. After deploying, confirm the runtime
identity can read `providence-cloudflare-auth-token`, then run a RAG request
against the deployed service and verify query embedding and reranking complete
(for example, via the fetcher trace timings and `rerank_model_calls`).

The LangGraph architecture provides a robust, extensible foundation for the RAG pipeline, enabling clear separation of concerns and easy maintenance of each processing stage.

## Streaming SSE endpoint

The API also exposes `POST /rag/chat/stream`. It accepts the same JSON body as `/rag/chat` and returns `text/event-stream` events. The stream reports planner, retrieval, generation, and context progress, streams Thinker output fragments, and finally sends a `final_answer` event containing the normal `ChatResponse` payload.

While the Thinker runs on the full-model path, the endpoint emits `answer_delta` events carrying **raw structured-JSON fragments** (not display-ready answer text); the fragments are only validated into the final response after the stream ends. The bundled frontend consumes this endpoint with `fetch()` (the request is a POST with a JSON body) and renders the text from `final_answer.response`, ignoring the raw deltas.

Typical event order (`answer_delta` repeats between `generation_started` and `generation_completed`; the fast-model path emits none):

```text
pipeline_started
planner_started
planner_completed
retrieval_started
retrieval_completed
generation_started
answer_delta (repeats)
generation_completed
context_started
context_completed
final_answer
pipeline_completed
```

Unrecoverable errors are sent as a `pipeline_error` event.
