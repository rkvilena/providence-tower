---
spec: c4/1
level: 1
status: current
verified_at: 9829fdb
---
# Providence Tower v2 — C1 Context

Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)

```mermaid
flowchart TD
    %% C4 via flowchart (rules: ~/.config/opencode/fantine/diagram-style.md)
    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef component fill:#85bbf0,stroke:#5d82a8,color:#000000
    classDef extSystem fill:#999999,stroke:#6b6b6b,color:#ffffff

    person_user["YS FAN<br/>[Person]<br/>---<br/>Asks Ys-series lore questions"]:::person
    person_developer["DEVELOPER<br/>[Person]<br/>---<br/>Runs benchmarks and offline pipelines"]:::person
    system_providence["PROVIDENCE TOWER V2<br/>[System: Python, FastAPI, LangGraph]<br/>---<br/>RAG answering over the Ys Wiki corpus"]:::system
    ext_cloudflare["CLOUDFLARE WORKERS AI<br/>[External System]<br/>---<br/>Query embeddings and reranker"]:::extSystem
    ext_openai["OPENAI API<br/>[External System]<br/>---<br/>Planner and Thinker inference"]:::extSystem
    ext_upstash_vector["UPSTASH VECTOR<br/>[External System]<br/>---<br/>Hosted vector index"]:::extSystem
    ext_upstash_redis["UPSTASH REDIS<br/>[External System]<br/>---<br/>Hosted history, cache, rate limits"]:::extSystem
    ext_redis_stack["REDIS STACK<br/>[External System]<br/>---<br/>Local vector index and Redis text store"]:::extSystem
    ext_yswiki["YS WIKI<br/>[External System]<br/>---<br/>MediaWiki source pages"]:::extSystem

    person_user -->|"Asks Ys questions<br/>[HTTPS/SSE]"| system_providence
    person_developer -->|"Runs offline benchmarks and ingestion<br/>[CLI]"| system_providence
    system_providence -->|"Embeds queries, reranks candidates<br/>[HTTPS/REST]"| ext_cloudflare
    system_providence -->|"Plans queries, generates answers<br/>[HTTPS/JSON]"| ext_openai
    system_providence -->|"Searches chunk vectors<br/>[HTTPS/REST]"| ext_upstash_vector
    system_providence -->|"Stores history, cache, rate limits<br/>[HTTPS/Redis]"| ext_upstash_redis
    system_providence -->|"Local vector and Redis text store<br/>[Redis protocol]"| ext_redis_stack
    system_providence -->|"Ingests wiki pages offline<br/>[MediaWiki API/HTTPS]"| ext_yswiki
```

## Elements

| ID | Name | Type | Responsibility | Evidence |
|----|------|------|----------------|----------|
| person_user | Ys Fan | Person | Asks Ys-series lore questions through the chat UI or API | core/static/index.html |
| person_developer | Developer | Person | Runs pytest, the golden benchmark, answer evaluation, and corpus ingestion; reads reports | test/README.md |
| system_providence | Providence Tower v2 | System | Retrieval-augmented question answering over the Ys Wiki corpus | core/api/main.py; core/rag/rag_graph.py |
| ext_cloudflare | Cloudflare Workers AI | External | Hosted BGE-small query embedding and BGE reranker inference | core/inference/cloudflare_workers_ai.py; core/rag/reranker.py |
| ext_openai | OpenAI API | External | Planner and Thinker chat model inference | core/rag/planner.py#LlmPlanner; core/rag/thinker.py#ThinkerNode |
| ext_upstash_vector | Upstash Vector | External | Hosted vector index used when VECTOR_STORE_PROVIDER=upstash | core/vector_store/upstash_vector.py#UpstashVectorStore; core/vector_store_factory.py#create_vector_store |
| ext_upstash_redis | Upstash Redis | External | Hosted Redis backing text pools: history, cache, rate limiter | core/redis_client.py#_build_pool; core/rag/history.py#RedisHistoryStore |
| ext_redis_stack | Redis Stack | External | Local/self-hosted Redis Stack serving vector index and text pools | core/vector_store/local_redis.py#LocalRedisVectorStore; core/redis_client.py#_build_pool |
| ext_yswiki | Ys Wiki (MediaWiki) | External | Source wiki corpus fetched by the offline ingestion CLI | core/ingestion/mediawiki_ingestor.py#MediaWikiAPIClient; core/ingestion/ingest.py |

## Relationships

| From | To | Intent | Tech |
|------|----|--------|------|
| person_user | system_providence | Asks Ys questions | HTTPS/SSE |
| person_developer | system_providence | Runs offline benchmarks and ingestion | CLI |
| system_providence | ext_cloudflare | Embeds queries and reranks candidates | HTTPS/REST |
| system_providence | ext_openai | Plans queries and generates answers | HTTPS/JSON |
| system_providence | ext_upstash_vector | Searches chunk vectors | HTTPS/REST |
| system_providence | ext_upstash_redis | Stores history, cache, and rate limits | HTTPS/Redis |
| system_providence | ext_redis_stack | Uses as local vector and Redis text store | Redis protocol |
| system_providence | ext_yswiki | Ingests wiki pages offline | MediaWiki API/HTTPS |
