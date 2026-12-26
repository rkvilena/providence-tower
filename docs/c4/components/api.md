---
spec: c4/1
level: 3
status: current
verified_at: 9829fdb
container: container_api
---
# API Service — C3 Components
Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)
```mermaid
flowchart TD
    %% C4 via flowchart (rules: ~/.config/opencode/fantine/diagram-style.md)
    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef component fill:#85bbf0,stroke:#5d82a8,color:#000000
    classDef extSystem fill:#999999,stroke:#6b6b6b,color:#ffffff

    subgraph container_api_scope ["API Service [Container]"]
        direction LR
        component_api_routes["HTTP ROUTES<br/>[Component: FastAPI, Pydantic, Redis Lua]<br/>---<br/>Chat, SSE, session-clear, health, rate limiting"]:::component
        component_api_service["RAG SERVICE & GRAPH<br/>[Component: Python, LangGraph]<br/>---<br/>History and SSE orchestration around the planner→fetcher→thinker→context graph"]:::component
        component_api_planner["PLANNER NODE<br/>[Component: Python, LangChain]<br/>---<br/>Manual or LLM query planning and entity extraction"]:::component
        component_api_fetcher["FETCHER NODE<br/>[Component: Python, numpy]<br/>---<br/>Embed, hybrid search, rerank, merge hits"]:::component
        component_api_thinker["THINKER NODE<br/>[Component: Python, LangChain]<br/>---<br/>Routing, context budget, answer JSON, references"]:::component
        component_api_history["SESSION HISTORY STORE<br/>[Component: Python, Redis]<br/>---<br/>Per-session Q&A turns with window and TTL"]:::component
        component_api_adapters["BACKEND ADAPTERS<br/>[Component: Python, requests, redis-py, httpx]<br/>---<br/>Cloudflare AI client, Redis pools, vector store factory, chunk-ID lookup/delete and hash/id enumeration"]:::component
    end
    style container_api_scope fill:none,stroke:#666666,stroke-dasharray: 5 5

    ext_openai["OPENAI API<br/>[External System]<br/>---<br/>Planner and Thinker chat models"]:::extSystem
    ext_cloudflare["CLOUDFLARE WORKERS AI<br/>[External System]<br/>---<br/>Hosted embedding and reranker models"]:::extSystem
    ext_upstash_vector["UPSTASH VECTOR<br/>[External System]<br/>---<br/>Hosted vector index"]:::extSystem

    component_api_routes -->|"Calls run_rag, stream_rag, clear_session<br/>[Python call]"| component_api_service
    component_api_service -->|"Loads and appends turns via adapters<br/>[Redis list]"| component_api_history
    component_api_service -->|"Runs graph node<br/>[Python call]"| component_api_planner
    component_api_service -->|"Runs graph node<br/>[Python call]"| component_api_fetcher
    component_api_service -->|"Runs graph node with on_delta<br/>[Python call]"| component_api_thinker
    component_api_planner -->|"Plans complex queries when LLM routed<br/>[HTTPS/JSON]"| ext_openai
    component_api_thinker -->|"Generates ThinkerState JSON, streamed on full path<br/>[HTTPS/JSON]"| ext_openai
    component_api_fetcher -->|"Embeds queries, searches vectors, reranks candidates<br/>[Python call]"| component_api_adapters
    component_api_history -->|"Reads, appends and trims session turns<br/>[Redis list ops]"| component_api_adapters
    component_api_adapters -->|"Calls Workers AI embedding and rerank endpoints<br/>[HTTPS/REST]"| ext_cloudflare
    component_api_adapters -->|"Searches hosted vector index<br/>[HTTPS/REST]"| ext_upstash_vector
```
## Elements
| ID | Name | Type | Responsibility | Evidence |
|----|------|------|----------------|----------|
| component_api_routes | HTTP Routes | Component | FastAPI chat, SSE stream, session clear and health routes; schemas; per-IP sliding-window rate limiting | core/api/routes/rag.py; core/api/routes/health.py; core/api/schemas.py; core/api/rate_limiter.py |
| component_api_service | RAG Service & Graph | Component | RagService wraps history and SSE translation around RagGraph's sequential planner → fetcher → thinker → context run | core/api/service.py#RagService; core/rag/rag_graph.py#RagGraph; core/rag/context.py#ContextNode |
| component_api_planner | Planner Node | Component | Manual or LLM query planning with complexity routing and entity extraction | core/rag/planner.py#PlannerNode |
| component_api_fetcher | Fetcher Node | Component | Embeds each planned query via Cloudflare, hybrid-searches the vector store, reranks via CloudflareReranker and merges unique hits | core/rag/fetcher.py#FetcherNode; core/rag/reranker.py#CloudflareReranker |
| component_api_thinker | Thinker Node | Component | Skip/cache/fast-model routing, context budgeting, streamed or validated answer JSON, fallback and references | core/rag/thinker.py#ThinkerNode; core/rag/thinker_cache.py#ThinkerCache |
| component_api_history | Session History Store | Component | Redis list of Q&A turns per session with window trimming and TTL | core/rag/history.py#RedisHistoryStore |
| component_api_adapters | Backend Adapters | Component | Cloudflare AI client, Redis text/binary pools for Upstash Redis or Redis Stack, vector store factory and drivers, plus chunk-ID existence/deletion, `content_hash` read-back and id enumeration on the store protocol | core/inference/cloudflare_workers_ai.py#CloudflareWorkersAIClient; core/redis_client.py#get_text_client; core/vector_store_factory.py#create_vector_store; core/vector_store/protocol.py#VectorStoreProtocol; core/vector_store/local_redis.py#LocalRedisVectorStore; core/vector_store/upstash_vector.py#UpstashVectorStore |
## Relationships
| From | To | Intent | Tech |
|------|----|--------|------|
| component_api_routes | component_api_service | Calls run_rag, stream_rag, clear_session | Python call |
| component_api_service | component_api_history | Loads and appends turns via adapters | Redis list |
| component_api_service | component_api_planner | Runs graph node | Python call |
| component_api_service | component_api_fetcher | Runs graph node | Python call |
| component_api_service | component_api_thinker | Runs graph node with on_delta | Python call |
| component_api_planner | ext_openai | Plans complex queries when LLM routed | HTTPS/JSON |
| component_api_thinker | ext_openai | Generates ThinkerState JSON, streamed on full path | HTTPS/JSON |
| component_api_fetcher | component_api_adapters | Embeds queries, searches vectors, reranks candidates | Python call |
| component_api_history | component_api_adapters | Reads, appends and trims session turns | Redis list ops |
| component_api_adapters | ext_cloudflare | Calls Workers AI embedding and rerank endpoints | HTTPS/REST |
| component_api_adapters | ext_upstash_vector | Searches hosted vector index | HTTPS/REST |
