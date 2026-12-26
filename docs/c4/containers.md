---
spec: c4/1
level: 2
status: current
verified_at: 9829fdb
---
# Providence Tower v2 — C2 Containers

Legend: person_* person · system_* system in scope · ext_* external system · container_* container · component_<container>_* component · → intent (tech)

```mermaid
flowchart TD
    %% C4 via flowchart (rules: ~/.config/opencode/fantine/diagram-style.md)
    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef component fill:#85bbf0,stroke:#5d82a8,color:#000000
    classDef extSystem fill:#999999,stroke:#6b6b6b,color:#ffffff

    subgraph system_providence_scope ["Providence Tower v2 [System]"]
        direction LR
        container_web_ui["CHAT WEB UI<br/>[Container: HTML/JS]<br/>---<br/>Chat UI that calls the API and renders answers"]:::container
        container_api["API SERVICE<br/>[Container: Python 3.11, FastAPI, LangGraph]<br/>---<br/>Serves HTTP/SSE routes and runs the RAG graph in-process"]:::container
        container_corpus_cli["CORPUS PREPARATION CLIs<br/>[Container: Python 3.11, sentence-transformers]<br/>---<br/>Offline corpus pipeline"]:::container
        container_benchmark_harness["BENCHMARK & EVAL HARNESS<br/>[Container: Python 3.11, pytest]<br/>---<br/>Runs golden questions and reports quality"]:::container
    end
    style system_providence_scope fill:none,stroke:#666666,stroke-dasharray: 5 5

    person_user["YS FAN<br/>[Person]<br/>---<br/>Asks Ys-series lore questions"]:::person
    person_developer["DEVELOPER<br/>[Person]<br/>---<br/>Runs benchmarks and offline pipelines"]:::person
    ext_cloudflare["CLOUDFLARE WORKERS AI<br/>[External System]<br/>---<br/>Query embeddings and reranking"]:::extSystem
    ext_openai["OPENAI API<br/>[External System]<br/>---<br/>Planner and Thinker LLMs"]:::extSystem
    ext_upstash_vector["UPSTASH VECTOR<br/>[External System]<br/>---<br/>Hosted vector index"]:::extSystem
    ext_upstash_redis["UPSTASH REDIS<br/>[External System]<br/>---<br/>Hosted history, cache, rate limits"]:::extSystem
    ext_redis_stack["REDIS STACK<br/>[External System]<br/>---<br/>Local vector index and Redis text store"]:::extSystem
    ext_yswiki["YS WIKI<br/>[External System]<br/>---<br/>MediaWiki source pages"]:::extSystem

    person_user -->|"Opens chat UI<br/>[HTTPS]"| container_web_ui
    person_user -->|"May call endpoints directly<br/>[HTTPS/JSON, SSE]"| container_api
    person_developer -->|"Runs benchmarks and reads reports<br/>[CLI]"| container_benchmark_harness
    person_developer -->|"Runs corpus preparation<br/>[CLI]"| container_corpus_cli
    container_web_ui -->|"Posts queries, streams answers, clears sessions<br/>[HTTPS/JSON, SSE]"| container_api
    container_benchmark_harness -->|"Drives the RAG service in-process<br/>[Python call]"| container_api
    container_api -->|"Embeds queries, reranks candidates<br/>[HTTPS/REST]"| ext_cloudflare
    container_api -->|"Plans queries, generates answers<br/>[HTTPS/JSON]"| ext_openai
    container_api -->|"Searches chunk vectors<br/>[HTTPS/REST]"| ext_upstash_vector
    container_api -->|"Reads/writes history, cache, rate limits<br/>[HTTPS/Redis]"| ext_upstash_redis
    container_api -->|"Reads/writes vectors, history, cache, rate limits<br/>[Redis protocol]"| ext_redis_stack
    container_corpus_cli -->|"Fetches pages and redirects<br/>[MediaWiki API/HTTPS]"| ext_yswiki
    container_corpus_cli -->|"Seeds embedded chunks<br/>[HTTPS/REST]"| ext_upstash_vector
    container_corpus_cli -->|"Writes embedded chunks<br/>[Redis protocol]"| ext_redis_stack
```


## Elements

| ID | Name | Type | Responsibility | Evidence |
|----|------|------|----------------|----------|
| container_web_ui | Chat Web UI | Static web application | Sends questions to /rag/chat/stream and renders the final_answer payload | core/static/index.html; core/static/js/chat.js; core/static/js/chat-api.js |
| container_api | API Service | Service | Hosts HTTP/SSE routes, rate limiting, history orchestration and the in-process RAG graph | core/api/main.py; core/api/routes/rag.py; core/api/service.py; core/rag/rag_graph.py |
| container_corpus_cli | Corpus Preparation CLIs | Batch CLI | Converts Ys Wiki pages into chunked embeddings exported as artifacts, then reconciles them into Redis Stack or Upstash Vector | core/ingestion/ingest.py; core/chunking/chunk.py; core/embedding/embed.py; core/embedding/seed_embeddings.py |
| container_benchmark_harness | Benchmark & Evaluation Harness | Batch CLI | Runs golden questions through the in-process RAG service, evaluates answers deterministically, and renders reports | test/run_benchmark.py; test/benchmark_runner.py; test/benchmark_evaluator.py; test/benchmark_report.py |

## Relationships

| From | To | Intent | Tech |
|------|----|--------|------|
| person_user | container_web_ui | Opens chat UI | HTTPS |
| person_user | container_api | May call endpoints directly | HTTPS/JSON, SSE |
| person_developer | container_benchmark_harness | Runs benchmarks and reads reports | CLI |
| person_developer | container_corpus_cli | Runs corpus preparation | CLI |
| container_web_ui | container_api | Posts queries, streams answers, clears sessions | HTTPS/JSON, SSE |
| container_benchmark_harness | container_api | Drives the RAG service in-process | Python call |
| container_api | ext_cloudflare | Embeds planned queries and reranks candidates | HTTPS/REST |
| container_api | ext_openai | Plans queries and generates answers | HTTPS/JSON |
| container_api | ext_upstash_vector | Searches chunk vectors | HTTPS/REST |
| container_api | ext_upstash_redis | Reads/writes history, cache, rate limits | HTTPS/Redis |
| container_api | ext_redis_stack | Reads/writes vectors, history, cache, rate limits | Redis protocol |
| container_corpus_cli | ext_yswiki | Fetches pages and redirects | MediaWiki API/HTTPS |
| container_corpus_cli | ext_upstash_vector | Seeds embedded chunks | HTTPS/REST |
| container_corpus_cli | ext_redis_stack | Writes embedded chunks | Redis protocol |
